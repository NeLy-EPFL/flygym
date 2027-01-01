import copy

import mujoco as mj
import mujoco_warp as mjw
import numpy as np
import warp as wp

from flygym.vision.retina import Retina


@wp.kernel
def wp_average_rays_by_ommatidium(
    packed_rgb: wp.array2d[wp.uint32],
    rgb_adr: wp.array[int],
    pale_type_mask: wp.array[int],
    rays_per_ommatidia: int,
    readouts: wp.array4d[float],
):
    """Average the rays of each ommatidium, in the color channel of its type.

    This kernel is to be launched with a 3D launch configuration of
    `(n_worlds, n_eyes, n_ommatidia)`.

    Args:
        packed_rgb (wp.array of shape (n_worlds, n_rays_total), type uint32):
            Color of each ray, packed as `0xAARRGGBB`.
        rgb_adr (wp.array of shape (n_eyes,), type int32):
            Index of the first ray of each eye. The rays of an eye are ordered by
            ommatidium, then by ray number.
        pale_type_mask (wp.array of shape (n_ommatidia,), type int32):
            1 for pale and 0 for yellow ommatidia.
        rays_per_ommatidia (int): Number of rays to average.
        readouts (wp.array of shape (n_worlds, n_eyes, n_ommatidia, 2), type float32):
            Destination array. Only the channel of each ommatidium's type is written.
    """
    world, eye, ommatidium = wp.tid()
    first_ray = rgb_adr[eye] + ommatidium * rays_per_ommatidia
    channel = pale_type_mask[ommatidium]
    # Yellow ommatidia read green (bits 8 to 15), pale ones blue (bits 0 to 7)
    shift = wp.uint32(8 * (1 - channel))
    total = wp.uint32(0)
    for i in range(rays_per_ommatidia):
        color = packed_rgb[world, first_ray + i]
        total += (color >> shift) & wp.uint32(0xFF)
    readouts[world, eye, ommatidium, channel] = wp.float32(total) / (
        255.0 * wp.float32(rays_per_ommatidia)
    )


@wp.kernel
def wp_unpack_eye_images(
    packed_rgb: wp.array2d[wp.uint32],
    rgb_adr: wp.array[int],
    is_visible: wp.array2d[wp.bool],
    images: wp.array4d[wp.vec3ub],
):
    """Unpack the images of the eye cameras. Pixels that are not visible stay black.

    This kernel is to be launched with a 4D launch configuration of
    `(n_worlds, n_eyes, height, width)`.

    Args:
        packed_rgb (wp.array of shape (n_worlds, n_rays_total), type uint32):
            Color of each ray, packed as `0xAARRGGBB`.
        rgb_adr (wp.array of shape (n_eyes,), type int32):
            Index of the first ray of each eye.
        is_visible (wp.array of shape (height, width), type bool):
            Whether each pixel is in the field of view of the camera.
        images (wp.array of shape (n_worlds, n_eyes, height, width), type vec3ub):
            Destination array, filled with zeros.
    """
    world, eye, row, col = wp.tid()
    if is_visible[row, col]:
        color = packed_rgb[world, rgb_adr[eye] + row * is_visible.shape[1] + col]
        images[world, eye, row, col] = wp.vec3ub(
            wp.uint8((color >> wp.uint32(16)) & wp.uint32(0xFF)),
            wp.uint8((color >> wp.uint32(8)) & wp.uint32(0xFF)),
            wp.uint8(color & wp.uint32(0xFF)),
        )


class EyeRayTracer:
    """Renders what the eyes of one fly see by casting rays.

    This implements `Retina(render_method="raytrace")` with MuJoCo Warp's ray-casting
    renderer. It runs on Warp's default device: the GPU if there is one, otherwise a
    single CPU thread. `Simulation` and `GPUSimulation` create it when needed, so you
    normally don't have to.

    Colors, textures and other model properties are read once, when this object is
    created. Shadows, reflections and transparency are not rendered.

    Args:
        mj_model: Compiled MuJoCo model.
        retina: Retina with `render_method="raytrace"`.
        eye_camera_ids: IDs of the left and right eye cameras in `mj_model`.
        mjw_model: MuJoCo Warp counterpart of `mj_model`. Created if not given.
        n_worlds: Number of parallel worlds.
    """

    def __init__(
        self,
        mj_model: mj.MjModel,
        retina: Retina,
        eye_camera_ids: np.ndarray,
        *,
        mjw_model: mjw.Model | None = None,
        n_worlds: int = 1,
    ) -> None:
        self.n_worlds = n_worlds
        self._retina = retina
        self._eye_camera_ids = [int(cam_id) for cam_id in eye_camera_ids]
        self._mj_model = mj_model
        self._mjw_model = mjw_model or _put_model_for_rendering(mj_model)
        self._copied_mjw_data = None
        self._pale_type_mask = wp.array(retina.pale_type_mask, dtype=wp.int32)

        # Keep the rays of each ommatidium together: nearby rays are faster to cast
        left, right = retina.get_rays("left"), retina.get_rays("right")
        self._ommatidia_context = self._create_context(
            origins=np.stack([left[0], right[0]])[:, :, None],
            directions=np.stack([left[1], right[1]]).swapaxes(1, 2),
        )
        # Only created if the user queries images, because it needs more memory
        self._image_context = None
        self._is_pixel_visible = None

    def _create_context(
        self, origins: np.ndarray, directions: np.ndarray
    ) -> mjw.RenderContext:
        """Create a MuJoCo Warp renderer that casts the given rays.

        This is a hack. MuJoCo Warp's renderer is meant to render camera images, for
        which it casts one ray per pixel. We therefore create a renderer for two cameras
        whose images have as many pixels as we have rays, and then overwrite its rays
        with ours. MuJoCo Warp still moves the rays with the cameras, finds what they
        hit, and computes the colors.

        The images are one pixel wide because MuJoCo Warp stores the rays of wider
        images in tiles, but the colors row by row. With a single column, both are in
        the order of `directions`, flattened.

        This relies on internals of MuJoCo Warp that may change without notice. The
        `test_raytrace_*` tests in tests/warp/test_vision.py check that it works.

        Args:
            origins: Start of each ray in the frame of its eye camera, in mm. Must be
                broadcastable to the shape of `directions`.
            directions: Unit vectors in the frame of the eye camera, of shape
                (2, n_rows, n_cols, 3) for the left and right eyes.
        """
        _, n_rows, n_cols, _ = directions.shape
        width, height = 1, n_rows * n_cols
        context = mjw.create_render_context(
            self._mj_model,
            nworld=self.n_worlds,
            cam_active=self._eye_camera_ids,
            cam_res=(width, height),
            render_rgb=True,
            render_depth=False,
            render_seg=False,
            render_skybox=True,
            # Skip the same geoms as the eye cameras (see `Simulation`)
            enabled_geom_groups=[0],
        )
        origins = np.broadcast_to(origins, directions.shape)
        context.ray.assign(directions.reshape(-1, 3).astype(np.float32))
        context.ray_offset.assign(origins.reshape(-1, 3).astype(np.float32))
        # Ray origins are only taken into account if there is an orthographic camera
        context.has_orthographic_camera = True
        return context

    def _cast_rays(
        self, data: mj.MjData | mjw.Data, context: mjw.RenderContext
    ) -> None:
        if isinstance(data, mj.MjData):
            data = self._copy_mjw_data(data)
        mjw.refit_bvh(self._mjw_model, data, context)
        mjw.render(self._mjw_model, data, context)

    def render_ommatidia(self, data: mj.MjData | mjw.Data) -> wp.array:
        """Compute the ommatidia readouts for the body and camera poses in `data`.

        Args:
            data: Simulation state, with up-to-date poses. If this is a `mujoco.MjData`,
                `n_worlds` must be 1.

        Returns:
            A Warp array of shape (n_worlds, 2, n_ommatidia, 2). See
            `Simulation.get_ommatidia_readouts` for the last three dimensions.
        """
        self._cast_rays(data, self._ommatidia_context)
        readouts = wp.zeros(
            (self.n_worlds, 2, self._pale_type_mask.size, 2), dtype=wp.float32
        )
        wp.launch(
            wp_average_rays_by_ommatidium,
            dim=readouts.shape[:3],
            inputs=[
                self._ommatidia_context.rgb_data,
                self._ommatidia_context.rgb_adr,
                self._pale_type_mask,
                self._retina.rays_per_ommatidia,
            ],
            outputs=[readouts],
        )
        return readouts

    def render_images(self, data: mj.MjData | mjw.Data) -> wp.array:
        """Render the fisheye-corrected images of the two eye cameras.

        Args:
            data: See `render_ommatidia`.

        Returns:
            A Warp array of shape (n_worlds, 2, height, width) with elements of type
            `vec3ub` (uint8 RGB).
        """
        if self._image_context is None:
            directions, is_visible = self._retina.get_image_rays()
            self._image_context = self._create_context(
                origins=np.zeros(3), directions=np.stack([directions] * 2)
            )
            self._is_pixel_visible = wp.array(is_visible, dtype=wp.bool)
        self._cast_rays(data, self._image_context)
        images = wp.zeros(
            (self.n_worlds, 2, *self._is_pixel_visible.shape), dtype=wp.vec3ub
        )
        wp.launch(
            wp_unpack_eye_images,
            dim=images.shape,
            inputs=[
                self._image_context.rgb_data,
                self._image_context.rgb_adr,
                self._is_pixel_visible,
            ],
            outputs=[images],
        )
        return images

    def _copy_mjw_data(self, mj_data: mj.MjData) -> mjw.Data:
        """Copy everything that the renderer needs from `mj_data` to Warp."""
        if self.n_worlds != 1:
            raise ValueError("A MuJoCo MjData can only be rendered if n_worlds is 1.")
        if self._copied_mjw_data is None:
            self._copied_mjw_data = mjw.make_data(self._mj_model)
        for name in (
            "geom_xpos",
            "geom_xquat",
            "cam_xpos",
            "cam_xmat",
            "light_xpos",
            "light_xdir",
            "flexvert_xpos",
        ):
            dst = getattr(self._copied_mjw_data, name)
            src = getattr(mj_data, name)
            dst.assign(wp.array(src, dtype=dst.dtype, shape=dst.shape))
        return self._copied_mjw_data


def _put_model_for_rendering(mj_model: mj.MjModel) -> mjw.Model:
    """Convert a model to MuJoCo Warp, dropping physics options that MuJoCo Warp does
    not (always) support and that have no effect on rendering."""
    mj_model = copy.copy(mj_model)
    mj_model.opt.noslip_iterations = 0
    mj_model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_MULTICCD
    return mjw.put_model(mj_model)
