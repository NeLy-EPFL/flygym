from collections.abc import Mapping
from os import PathLike
from typing import Literal, Optional, get_args

import numpy as np
import numba as nb
import yaml
from scipy.spatial.transform import Rotation

from flygym.compose.fly.neuromechfly import BODY_VERSIONS

Eye = Literal["left", "right"]
RenderMethod = Literal["camera", "raytrace"]


class Retina:
    """
    This class handles the simulation of the fly's visual input.
    Calculation in this class is vectorized and parallelized using Numba.
    The image dimensions and fisheye parameters (``nrows``, ``ncols``,
    ``zoom``, ``distortion_coefficient``) must not be modified after
    construction.

    There are two ways to compute what each ommatidium sees, chosen with
    ``render_method``:

    - ``"camera"``: render one image per eye, correct its perspective with a
      fisheye effect, and average the pixels that belong to each ommatidium.
    - ``"raytrace"``: cast rays into the scene from each ommatidium, spread
      around its optical axis with a Gaussian receptive field, and average their
      colors. This requires the ``warp`` extra
      (``pip install "flygym[warp]"``) and also works in ``GPUSimulation``.
      The approach is similar to CompoundRay
      ([Millward et al., 2022](https://doi.org/10.7554/eLife.73893)).

    If the eye map has measured lens positions and optical axes
    (``NeuroMechFly(eye_map="zhao2025")``), the rays use them. Otherwise, all
    rays start from the eye camera, and the optical axis of each ommatidium is
    the mean direction of the pixels that belong to it with ``"camera"``.

    This class only prepares the rays; ``Simulation`` casts them.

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
    render_method : str
        How ommatidia readings are computed, ``"camera"`` or ``"raytrace"``.
    rays_per_ommatidia : int
        Number of rays cast from each ommatidium.
    ommatidia_fwhm : float
        Width of the field of view of each ommatidium in degrees, given as the
        Full Width at Half Maximum (FWHM) of its sensitivity.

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
    render_method : str
        How to compute ommatidia readings, ``"camera"`` (default) or
        ``"raytrace"`` (see above).
    rays_per_ommatidia : int
        Number of rays cast from each ommatidium. More rays give a more
        accurate average, at a proportional cost. Only used if
        ``render_method`` is ``"raytrace"``.
    ommatidia_fwhm : float
        Width of the field of view of each ommatidium, in degrees. An
        ommatidium is most sensitive to light along its optical axis, and its
        sensitivity falls off with the angle from it as a Gaussian. This is the
        FWHM of that Gaussian, also called the acceptance angle (Δρ). Larger values
        give a blurrier image. Only used if ``render_method`` is ``"raytrace"``:
        with ``"camera"``, the eye map determines what each ommatidium sees.

        The default of 5.7° is based on
        [Clark et al. (2011)](https://doi.org/10.1016/j.neuron.2011.05.023), citing
        [Stavenga (2003)](https://pure.rug.nl/ws/files/6670631/2003JCompPhysiolAStavenga2.pdf).
        Alternative reported values include 8.23°
        ([Gonzalez-Bellido et al., 2011](https://doi.org/10.1073/pnas.1014438108))
        and 7.70° (light-adapted) to 9.47° (dark-adapted)
        ([Juusola et al., 2017](https://doi.org/10.7554/eLife.26117)).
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
        render_method: RenderMethod = "camera",
        rays_per_ommatidia: int = 64,
        ommatidia_fwhm: float = 5.7,
    ) -> None:
        if render_method not in get_args(RenderMethod):
            raise ValueError(
                f"Invalid render_method {render_method!r}. Must be one of "
                f"{get_args(RenderMethod)}."
            )
        if rays_per_ommatidia < 1:
            raise ValueError("rays_per_ommatidia must be at least 1.")
        if ommatidia_fwhm <= 0:
            raise ValueError("ommatidia_fwhm must be positive.")
        self.render_method = render_method
        self.rays_per_ommatidia = rays_per_ommatidia
        self.ommatidia_fwhm = ommatidia_fwhm

        if vision_config_path is None or eye_map_path is None:
            # These match the eye cameras of FlyBody and the musculoskeletal fly.
            # NeuroMechFly passes the files of its own body version.
            default_spec = BODY_VERSIONS["wangchen2023"]
            vision_config_path = vision_config_path or default_spec.vision_config_path
            eye_map_path = eye_map_path or default_spec.eye_map_path

        # Load parameters from config files if not supplied
        with open(vision_config_path, "r") as f:
            vision_config = yaml.safe_load(f)

        self._lenses = None
        with np.load(eye_map_path) as eye_map:
            if ommatidia_id_map is None:
                if render_method == "raytrace" and "l_eye/lens" in eye_map:
                    self._lenses = _load_lenses(eye_map, vision_config)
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

        self._fovy = vision_config["fovy_per_eye"]

        # For each fisheye-corrected pixel, the flat index of its source pixel
        self._fisheye_lookup = self._make_fisheye_lookup(
            nrows, ncols, zoom, distortion_coefficient
        )

        if render_method == "raytrace" and self._lenses is None:
            lens_positions = np.zeros((self.num_ommatidia_per_eye, 3))
            self._lenses = {
                eye: (lens_positions, self._estimate_optical_axes(eye))
                for eye in get_args(Eye)
            }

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

    def get_rays(self, eye: Eye = "left") -> tuple[np.ndarray, np.ndarray]:
        """Return the rays to cast from the ommatidia of the given eye, in the
        frame of its eye camera (x right, y up, looking along -z).

        All ommatidia use the same pattern of rays around their optical axis: a
        spiral whose density follows the Gaussian sensitivity of the ommatidium
        (see ``ommatidia_fwhm``). The rays therefore count equally, and stay the
        same from frame to frame.

        Parameters
        ----------
        eye : str
            ``"left"`` or ``"right"``.

        Returns
        -------
        origins : np.ndarray
            Lens positions in mm, of shape (N, 3) for N ommatidia. They are all
            zero if the eye map has no measured lens positions.
        directions : np.ndarray
            Unit vectors of shape (rays_per_ommatidia, N, 3).
        """
        if self.render_method != "raytrace":
            raise ValueError("Rays are only defined if render_method is 'raytrace'.")
        if eye not in self._lenses:
            raise ValueError(f"eye must be 'left' or 'right', got {eye!r}.")
        lens_positions, optical_axes = self._lenses[eye]
        ray_directions = _spread_rays_around_axes(
            optical_axes, self.rays_per_ommatidia, self.ommatidia_fwhm
        )
        return lens_positions, ray_directions

    def get_image_rays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the rays that render the fisheye-corrected image of an eye
        camera, in the frame of the camera (see ``get_rays``).

        These rays are dense: there is one for every pixel, whereas ``get_rays``
        only returns a few for each ommatidium. ``Simulation.get_raw_vision``
        casts them if ``render_method`` is ``"raytrace"``. This replaces
        rendering a normal camera image and then correcting it with
        ``correct_fisheye``, because the rays already point in the corrected
        directions. They are the same for both eyes and all start from the
        camera.

        Returns
        -------
        directions : np.ndarray
            Unit vectors of shape (nrows, ncols, 3).
        is_visible : np.ndarray
            Boolean array of shape (nrows, ncols). Pixels that lie outside the
            field of view of the camera are False. Their directions are
            meaningless.
        """
        # The formula must match `_correct_fisheye`
        rows, cols = np.indices((self.nrows, self.ncols))
        dst_row_norm = (2 * rows - self.nrows) / self.nrows / self.zoom
        dst_col_norm = (2 * cols - self.ncols) / self.ncols / self.zoom
        dst_radius_norm_sq = dst_row_norm**2 + dst_col_norm**2
        is_visible = self._fisheye_lookup.reshape(self.nrows, self.ncols) != -1
        denom = 1 - self.distortion_coefficient * dst_radius_norm_sq + 1e-6
        denom[~is_visible] = 1

        half_height = np.tan(np.radians(self._fovy / 2))
        half_width = half_height * self.ncols / self.nrows
        x = dst_col_norm / denom * half_width
        y = -dst_row_norm / denom * half_height
        directions = np.stack([x, y, -np.ones_like(x)], axis=-1)
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        return directions, is_visible

    def _estimate_optical_axes(self, eye: Eye) -> np.ndarray:
        """Compute the mean viewing direction of the pixels of each ommatidium, in the
        frame of the eye camera."""
        directions, is_visible = self.get_image_rays()
        ommatidia_ids = self.get_ommatidia_id_map(eye) - 1
        is_used = is_visible & (ommatidia_ids >= 0)
        axes = np.zeros((self.num_ommatidia_per_eye, 3))
        np.add.at(axes, ommatidia_ids[is_used], directions[is_used])
        lengths = np.linalg.norm(axes, axis=1, keepdims=True)
        if (lengths == 0).any():
            raise ValueError("Some ommatidia lie outside the image of the eye camera.")
        return axes / lengths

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


def _load_lenses(
    eye_map: Mapping[str, np.ndarray], vision_config: dict
) -> dict[Eye, tuple[np.ndarray, np.ndarray]]:
    """Load the lens positions and optical axes of both eyes from an eye map, and
    convert them from the frame of the eye body to that of the eye camera."""
    lenses = {}
    for eye, prefix in (("left", "l_eye"), ("right", "r_eye")):
        camera = vision_config["sensors"][f"{prefix}_cam"]
        # Same as `eulerseq: XYZ` in the `mujoco_globals.yaml` of the body model. For
        # fixed axes, MuJoCo uses upper case and SciPy lower case.
        rotation = Rotation.from_euler("xyz", camera["orientation"]).as_matrix()
        axes = eye_map[f"{prefix}/axis"]
        lenses[eye] = (
            (eye_map[f"{prefix}/lens"] - camera["rel_pos"]) @ rotation,
            axes / np.linalg.norm(axes, axis=1, keepdims=True) @ rotation,
        )
    return lenses


def _spread_rays_around_axes(axes: np.ndarray, n_rays: int, fwhm: float) -> np.ndarray:
    """Spread rays around each axis with a 2D Gaussian density.

    The rays form a sunflower (golden angle) spiral, which covers all directions
    evenly. The angle of ray i from the axis is the (i + 0.5) / n_rays quantile of the
    2D Gaussian. A single ray goes along the axis.

    Args:
        axes: Unit vectors of shape (n_axes, 3).
        n_rays: Number of rays per axis.
        fwhm: Full Width at Half Maximum (FWHM) of the Gaussian, in degrees.

    Returns:
        Unit vectors of shape (n_rays, n_axes, 3).
    """
    if n_rays == 1:
        return axes[None]
    sigma = np.radians(fwhm) / np.sqrt(8 * np.log(2))
    ray_ids = np.arange(n_rays)
    off_axis_angles = sigma * np.sqrt(-2 * np.log(1 - (ray_ids + 0.5) / n_rays))
    golden_angle = np.pi * (3 - np.sqrt(5))
    spiral_angles = ray_ids * golden_angle

    # Two unit vectors perpendicular to each axis and to each other. Start from the
    # coordinate axis that is the most perpendicular to it.
    helpers = np.eye(3)[np.argmin(np.abs(axes), axis=1)]
    u = np.cross(axes, helpers)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(axes, u)

    off_axis_angles = off_axis_angles[:, None, None]
    spiral_angles = spiral_angles[:, None, None]
    return np.cos(off_axis_angles) * axes + np.sin(off_axis_angles) * (
        np.cos(spiral_angles) * u + np.sin(spiral_angles) * v
    )
