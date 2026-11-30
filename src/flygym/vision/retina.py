from os import PathLike
from typing import Literal, Optional

import numpy as np
import numba as nb
import yaml

Eye = Literal["left", "right"]


class Retina:
    """
    This class handles the simulation of the fly's visual input.
    Calculation in this class is vectorized and parallelized using Numba.
    The image dimensions and fisheye parameters (``nrows``, ``ncols``,
    ``zoom``, ``distortion_coefficient``) must not be modified after
    construction.

    Attributes
    ----------
    ommatidia_id_map : np.ndarray
        Integer NumPy array of shape (nrows, ncols) where the value
        indicates the ID of the ommatidium (starting from 1) in the
        fisheye-corrected image of the left eye. 0 indicates background
        (outside the hex lattice).
    ommatidia_id_map_right : np.ndarray
        Same as ``ommatidia_id_map``, but for the right eye.
    num_pixels_per_ommatidia : np.ndarray
        Integer NumPy array of shape (max(ommatidia_id_map),) where the
        value of each element indicates the number of raw pixels covered
        within each ommatidium of the left eye.
    num_pixels_per_ommatidia_right : np.ndarray
        Same as ``num_pixels_per_ommatidia``, but for the right eye.
    pale_type_mask : np.ndarray
        Integer NumPy array of shape (max(ommatidia_id_map),) where the
        value of each element indicates whether the ommatidium is pale-type
        (1) or yellow-type (0).
    distortion_coefficient : float
        A coefficient determining the extent of fisheye effect applied to
        the raw MuJoCo camera images.
    zoom : float
        A coefficient determining the zoom level when the fisheye effect is
        applied.
    nrows : int
        The number of rows in the raw image rendered by the MuJoCo camera.
    ncols : int
        The number of columns in the raw image rendered by the MuJoCo
        camera.

    Parameters
    ----------
    ommatidia_id_map : np.ndarray
        Integer NumPy array of shape (nrows, ncols) where the value
        indicates the ID of the ommatidium (starting from 1) in the left
        eye. 0 indicates background (outside the hex lattice). By default,
        the map in the eye map file is loaded.
    pale_type_mask : np.ndarray
        Integer NumPy array of shape (max(ommatidia_id_map),) where the
        value of each element indicates whether the ommatidium is pale-type
        (1) or yellow-type (0). Shared by both eyes. By default, the mask
        in the eye map file is used.
    distortion_coefficient : float
        A coefficient determining the extent of fisheye effect applied to
        the raw MuJoCo camera images. By default, the value indicated in
        the configuration file is used.
    zoom : float
        A coefficient determining the zoom level when the fisheye effect is
        applied. By default, the value indicated in the configuration file
        is used.
    nrows : int
        The number of rows in the raw image rendered by the MuJoCo camera.
        By default, the value indicated in the configuration file is used.
    ncols : int
        The number of columns in the raw image rendered by the MuJoCo
        camera. By default, the value used in the configuration file is
        used.
    ommatidia_id_map_right : np.ndarray, optional
        Same as ``ommatidia_id_map``, but for the right eye. It must have
        the same ommatidia IDs. By default, the ``ommatidia_id_map_right``
        array of the eye map file if it has one, otherwise the same map as
        the left eye. Since the right eye camera mirrors the left one, a
        shared map gives the right eye a mirrored layout.
    vision_config_path : PathLike, optional
        Path to the vision configuration file (e.g. ``vision.yaml`` of a
        NeuroMechFly body version), which provides the defaults of
        ``distortion_coefficient``, ``zoom``, ``nrows`` and ``ncols``. By
        default, the one of the ``"wangchen2023"`` NeuroMechFly body version,
        whose camera settings FlyBody and the musculoskeletal fly also use.
    eye_map_path : PathLike, optional
        Path to the ``.npz`` eye map file with ``ommatidia_id_map`` and
        ``pale_mask`` arrays (and optionally ``ommatidia_id_map_right``),
        which provides the defaults of the ommatidia maps and
        ``pale_type_mask``. By default, the one of the ``"wangchen2023"``
        NeuroMechFly body version (see ``vision_config_path``).
    """

    def __init__(
        self,
        ommatidia_id_map: Optional[np.ndarray] = None,
        pale_type_mask: Optional[np.ndarray] = None,
        distortion_coefficient: Optional[float] = None,
        zoom: Optional[float] = None,
        nrows: Optional[int] = None,
        ncols: Optional[int] = None,
        *,
        ommatidia_id_map_right: Optional[np.ndarray] = None,
        vision_config_path: Optional[PathLike] = None,
        eye_map_path: Optional[PathLike] = None,
    ) -> None:
        if vision_config_path is None or eye_map_path is None:
            # Imported here to keep this module independent of the fly models
            from flygym.compose.fly.neuromechfly import BODY_VERSIONS

            # These match the eye cameras of FlyBody and the musculoskeletal fly.
            # NeuroMechFly passes the files of its own body version.
            default_spec = BODY_VERSIONS["wangchen2023"]
            vision_config_path = vision_config_path or default_spec.vision_config_path
            eye_map_path = eye_map_path or default_spec.eye_map_path

        # Load parameters from config files if not supplied
        with open(vision_config_path, "r") as f:
            vision_config = yaml.safe_load(f)

        with np.load(eye_map_path) as eye_map:
            if ommatidia_id_map is None:
                ommatidia_id_map = eye_map["ommatidia_id_map"]
                if ommatidia_id_map_right is None:
                    ommatidia_id_map_right = eye_map.get("ommatidia_id_map_right")
            if pale_type_mask is None:
                pale_type_mask = eye_map["pale_mask"].astype(int)
        if ommatidia_id_map_right is None:
            ommatidia_id_map_right = ommatidia_id_map

        if distortion_coefficient is None:
            distortion_coefficient = vision_config["fisheye_distortion_coefficient"]

        if zoom is None:
            zoom = vision_config["fisheye_zoom"]

        if nrows is None:
            nrows = vision_config["raw_img_height_px"]

        if ncols is None:
            ncols = vision_config["raw_img_width_px"]

        self.ommatidia_id_map = ommatidia_id_map.astype(np.int16)
        self.ommatidia_id_map_right = ommatidia_id_map_right.astype(np.int16)
        self.num_pixels_per_ommatidia = _count_pixels_per_ommatidium(ommatidia_id_map)
        self.num_pixels_per_ommatidia_right = _count_pixels_per_ommatidium(
            ommatidia_id_map_right
        )
        self.num_ommatidia_per_eye = len(self.num_pixels_per_ommatidia)
        if len(self.num_pixels_per_ommatidia_right) != self.num_ommatidia_per_eye:
            raise ValueError(
                "The left and right ommatidia ID maps must have the same ommatidia."
            )
        self.pale_type_mask = pale_type_mask
        self.distortion_coefficient = distortion_coefficient
        self.zoom = zoom
        self.nrows = nrows
        self.ncols = ncols

        # For each fisheye-corrected pixel, the flat index of its source pixel
        self._fisheye_lookup = self._make_fisheye_lookup(
            nrows, ncols, zoom, distortion_coefficient
        )

    def get_ommatidia_id_map(self, eye: Eye = "left") -> np.ndarray:
        """Return the ommatidia ID map of the given eye."""
        return self._get_eye_maps(eye)[0]

    def _get_eye_maps(self, eye: Eye) -> tuple[np.ndarray, np.ndarray]:
        """Return the ommatidia ID map and the number of pixels per ommatidium
        of the given eye."""
        if eye == "left":
            return self.ommatidia_id_map, self.num_pixels_per_ommatidia
        if eye == "right":
            return self.ommatidia_id_map_right, self.num_pixels_per_ommatidia_right
        raise ValueError(f"eye must be 'left' or 'right', got {eye!r}.")

    def raw_image_to_hex_pxls(
        self, raw_img: np.ndarray, eye: Eye = "left"
    ) -> np.ndarray:
        """Given a raw image from an eye (one camera), simulate what the
        fly would see.

        Parameters
        ----------
        raw_img : np.ndarray
            RGB image with the shape (H, W, 3) returned by the camera,
            after fisheye correction.
        eye : str
            Eye that the image is from, ``"left"`` or ``"right"``.

        Returns
        -------
        np.ndarray
            Our simulation of what the fly might see through its compound
            eyes. It is a (N, 2) array where the first dimension is for the
            N ommatidia, and the second dimension is for the two channels.
        """
        ommatidia_id_map, num_pixels_per_ommatidia = self._get_eye_maps(eye)
        return self._raw_image_to_hex_pxls(
            raw_img, ommatidia_id_map, num_pixels_per_ommatidia, self.pale_type_mask
        )

    def fisheye_image_to_hex_pxls(
        self, raw_img: np.ndarray, eye: Eye = "left"
    ) -> np.ndarray:
        """Apply fisheye correction to a raw camera image and pool it into
        ommatidia readings in a single pass. This is equivalent to, but
        faster than, ``raw_image_to_hex_pxls(correct_fisheye(raw_img))``.

        Parameters
        ----------
        raw_img : np.ndarray
            Raw uint8 RGB image of shape (nrows, ncols, 3) returned by the
            camera.
        eye : str
            Eye that the image is from, ``"left"`` or ``"right"``.

        Returns
        -------
        np.ndarray
            A (N, 2) array of ommatidia readings, as in
            ``raw_image_to_hex_pxls``.
        """
        if raw_img.shape != (self.nrows, self.ncols, 3) or raw_img.dtype != np.uint8:
            raise ValueError(
                f"Expected a uint8 image of shape ({self.nrows}, {self.ncols}, 3), "
                f"got {raw_img.dtype} of shape {raw_img.shape}."
            )

        ommatidia_id_map, num_pixels_per_ommatidia = self._get_eye_maps(eye)
        return self._pool_fisheye_image(
            np.ascontiguousarray(raw_img),
            self._fisheye_lookup,
            ommatidia_id_map,
            num_pixels_per_ommatidia,
            self.pale_type_mask,
        )

    @staticmethod
    @nb.njit(cache=True)
    def _make_fisheye_lookup(nrows, ncols, zoom, distortion_coefficient):
        """For each pixel in the fisheye-corrected image, find the flat index of
        the source pixel in the raw image (-1 if out of bounds). The arithmetic
        must match `_correct_fisheye` exactly."""
        lookup = np.full(nrows * ncols, -1, dtype=np.int64)
        for dst_row in range(nrows):
            for dst_col in range(ncols):
                dst_row_norm = ((2 * dst_row - nrows) / nrows) / zoom
                dst_col_norm = ((2 * dst_col - ncols) / ncols) / zoom
                dst_radius_norm_sq = dst_col_norm**2 + dst_row_norm**2
                denom = 1 - (distortion_coefficient * dst_radius_norm_sq) + 1e-6
                src_row = int(((dst_row_norm / denom + 1) * nrows) / 2)
                src_col = int(((dst_col_norm / denom + 1) * ncols) / 2)
                # Beyond the radius where denom <= 0, the mapping folds back onto
                # mirrored copies of the image, so treat these pixels as out of bounds
                if denom > 0 and 0 <= src_row < nrows and 0 <= src_col < ncols:
                    lookup[dst_row * ncols + dst_col] = src_row * ncols + src_col
        return lookup

    @staticmethod
    @nb.njit(cache=True)
    def _pool_fisheye_image(
        raw_img,
        fisheye_lookup,
        ommatidia_id_map,
        num_pixels_per_ommatidia,
        pale_type_mask,
    ):
        """Same as `_raw_image_to_hex_pxls`, but reads each pixel through the
        fisheye lookup. Out-of-bounds pixels are black in the corrected image and
        therefore skipped. The accumulation order is kept the same so that results
        are bit-identical."""
        vals = np.zeros((len(num_pixels_per_ommatidia), 2))
        img_arr_flat = raw_img.reshape((-1, 3))
        hex_id_map_flat = ommatidia_id_map.ravel()
        for i in range(hex_id_map_flat.size):
            hex_pxl_id = hex_id_map_flat[i] - 1
            src_idx = fisheye_lookup[i]
            if hex_pxl_id != -1 and src_idx != -1:
                hex_pxl_size = num_pixels_per_ommatidia[hex_pxl_id]  # num raw pxls
                ch_idx = pale_type_mask[hex_pxl_id]
                vals[hex_pxl_id, ch_idx] += (
                    img_arr_flat[src_idx, ch_idx + 1] / hex_pxl_size
                )
        return vals / 255

    def hex_pxls_to_human_readable(
        self,
        ommatidia_reading: np.ndarray,
        color_8bit=False,
        default_value=0,
        eye: Eye = "left",
    ) -> np.ndarray:
        """Given the intensity readings for all ommatidia in one eye,
        convert them to an (nrows, ncols) image with hexagonal blocks that
        can be visualized as a human-readable image.

        Parameters
        ----------
        ommatidia_reading : np.ndarray
            Our simulation of what the fly might see through its compound
            eyes. It is a (N,) or (N, ...) array where the first dimension
            is for the number of ommatidia.
        color_8bit : bool
            If True, the returned image will be in 8-bit color. This speeds
            up rendering. Otherwise, the image will be in the same data
            type as the input ``ommatidia_reading``.
        default_value : int or float
            The value to use for pixels that are not covered by any ommatidium.
            By default, this is 0 (black).
        eye : str
            Eye that the reading is from, ``"left"`` or ``"right"``.

        Returns
        -------
        np.ndarray
            An (nrows, ncols, ...) image with hexagonal blocks that can be
            visualized as a human-readable image. The shape after the 0th
            dimension matches that of the input ``ommatidia_reading``.
        """
        # Flatten dimensions after ommatidia
        input_shape = ommatidia_reading.shape
        if input_shape[0] != self.num_ommatidia_per_eye:
            raise ValueError(
                "The 0th dimension of the ommatidia reading must match the number of "
                "ommatidia in the eye."
            )
        ommatidia_reading = ommatidia_reading.reshape(self.num_ommatidia_per_eye, -1)
        ommatidia_id_map = self.get_ommatidia_id_map(eye)

        # Use 8-bit color if requested (this speeds up rendering)
        dtype = np.uint8 if color_8bit else ommatidia_reading.dtype
        processed_image_flat = np.full(
            (ommatidia_id_map.size, *ommatidia_reading.shape[1:]),
            default_value,
            dtype=dtype,
        )
        if color_8bit:
            ommatidia_reading = ommatidia_reading * 255

        # Run JIT'ed resampling function
        self._hex_pxls_to_human_readable(
            ommatidia_reading, ommatidia_id_map, processed_image_flat
        )

        return processed_image_flat.reshape((*ommatidia_id_map.shape, *input_shape[1:]))

    def correct_fisheye(self, img: np.ndarray) -> np.ndarray:
        """
        The raw image rendered by the MuJoCo camera is rectilinear. This
        distorts the image and overrepresents the periphery of the field of
        view (the same angle near the periphery is reflected by a greater
        angle in the rendered image). This method applies a fisheye effect
        to make the same angle represented roughly equally anywhere within
        the field of view.

        Notes
        -----
        This implementation is based on https://github.com/Gil-Mor/iFish,
        MIT License.

        Parameters
        ----------
        img: np.ndarray
            The raw MuJoCo camera rendering as a NumPy array of shape
            (nrows, ncols, 3).

        Returns
        -------
        np.ndarray
            The corrected camera rendering as a NumPy array of shape
            (nrows, ncols, 3).

        """
        return self._correct_fisheye(
            img, self.nrows, self.ncols, self.zoom, self.distortion_coefficient
        )

    @staticmethod
    @nb.njit(parallel=False)
    def _raw_image_to_hex_pxls(
        raw_img, ommatidia_id_map, num_pixels_per_ommatidia, pale_type_mask
    ):
        vals = np.zeros((len(num_pixels_per_ommatidia), 2))
        img_arr_flat = raw_img.reshape((-1, 3))
        hex_id_map_flat = ommatidia_id_map.ravel()
        for i in nb.prange(hex_id_map_flat.size):
            hex_pxl_id = hex_id_map_flat[i] - 1
            if hex_pxl_id != -1:
                hex_pxl_size = num_pixels_per_ommatidia[hex_pxl_id]  # num raw pxls
                ch_idx = pale_type_mask[hex_pxl_id]
                vals[hex_pxl_id, ch_idx] += img_arr_flat[i, ch_idx + 1] / hex_pxl_size
        return vals / 255

    @staticmethod
    @nb.njit(parallel=True)
    def _hex_pxls_to_human_readable(
        ommatidia_reading, ommatidia_id_map, processed_image_flat
    ):
        hex_id_map_flat = ommatidia_id_map.ravel()
        for i in nb.prange(hex_id_map_flat.size):
            hex_pxl_id = hex_id_map_flat[i] - 1
            if hex_pxl_id != -1:
                processed_image_flat[i, :] = ommatidia_reading[hex_pxl_id, :]

    @staticmethod
    @nb.njit(parallel=True)
    def _correct_fisheye(img, nrows, ncols, zoom, distortion_coefficient):
        """Based on https://github.com/Gil-Mor/iFish, MIT License, but
        accelerated with Numba."""
        dst_img = np.zeros((nrows, ncols, 3), dtype="uint8")

        # easier to calculate if we traverse x, y in dst image
        for dst_row in nb.prange(nrows):
            for dst_col in nb.prange(ncols):
                # normalize row and col to be in interval of [-1, 1] and apply zoom
                dst_row_norm = ((2 * dst_row - nrows) / nrows) / zoom
                dst_col_norm = ((2 * dst_col - ncols) / ncols) / zoom

                # get normalized row and col dist from center, +1e-6 to avoid div by 0
                dst_radius_norm_sq = dst_col_norm**2 + dst_row_norm**2
                denom = 1 - (distortion_coefficient * dst_radius_norm_sq) + 1e-6
                src_row_norm = dst_row_norm / denom
                src_col_norm = dst_col_norm / denom

                # convert the normalized distorted row and col back to image pixels
                src_row = int(((src_row_norm + 1) * nrows) / 2)
                src_col = int(((src_col_norm + 1) * ncols) / 2)

                # if new pixel is in bounds copy from source pixel to destination pixel
                # (beyond the radius where denom <= 0, the mapping folds back onto
                # mirrored copies of the image, so these pixels are out of bounds)
                if denom > 0 and 0 <= src_row < nrows and 0 <= src_col < ncols:
                    dst_img[dst_row][dst_col] = img[src_row][src_col]

        return dst_img


def _count_pixels_per_ommatidium(ommatidia_id_map: np.ndarray) -> np.ndarray:
    """Number of pixels of each ommatidium (IDs from 1) in an ommatidia ID map."""
    return np.unique(ommatidia_id_map, return_counts=True)[1][1:]
