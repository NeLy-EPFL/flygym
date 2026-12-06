"""Experimental, on-demand compound-eye observations for GPUSimulation."""

import mujoco as mj
import mujoco_warp as mjw
import torch
import warp as wp

from flygym.vision.device_retina import DeviceRetina
from flygym.vision.retina import Retina
from flygym.warp.rendering import update_render_geometry_gpu
from flygym.warp.simulation import GPUSimulation
from flygym.warp.utils import get_rgb_selected_worlds_and_cameras


class WarpEyeSensor:
    """Render a fly's two eye cameras in every world and pool on the simulation GPU.

    Construct after adding vision to the fly and configuring the simulation/video
    renderer. Observations are independent float32 tensors in world, left/right
    eye, ommatidium, yellow/pale order. Reading does not step the simulation.
    """

    def __init__(self, sim: GPUSimulation, fly_name: str) -> None:
        eye_ids = sim._intern_eye_camera_ids_by_fly.get(fly_name)
        if eye_ids is None or len(eye_ids) != 2:
            raise ValueError(
                f"Expected two eye cameras for {fly_name!r}. Call fly.add_vision()."
            )

        self._sim = sim
        self._model = sim.mjw_model
        warp_device = sim.mjw_data.qpos.device
        if not warp_device.is_cuda:
            raise ValueError("WarpEyeSensor requires a simulation on a CUDA device.")
        self._device = torch.device(wp.device_to_torch(warp_device))
        retina = sim.retina if sim.retina is not None else Retina()
        self._retina = DeviceRetina(retina, self._device)
        self._shape = (sim.n_worlds, 2, retina.nrows, retina.ncols, 3)
        with wp.ScopedDevice(warp_device):
            self._render_data = mjw.put_data(
                sim.mj_model, mj.MjData(sim.mj_model), nworld=sim.n_worlds
            )
            self._context = mjw.create_render_context(
                mjm=sim.mj_model,
                nworld=sim.n_worlds,
                cam_active=eye_ids.tolist(),
                cam_res=(retina.ncols, retina.nrows),
                render_rgb=True,
                render_depth=False,
                render_seg=False,
                # FlyGym's video renderer strips complex mesh textures before
                # GPU rendering. Keep the shared world and video materials intact.
                use_textures=False,
                # CPU eye cameras hide group 1 (markers) and 2 (occluding segments).
                enabled_geom_groups=[0],
            )
            self._world_ids = wp.array(list(range(sim.n_worlds)), dtype=wp.int32)
            # MJWarp's rgb_adr is indexed by active camera slot, in cam_active order.
            self._eye_slots = wp.array([0, 1], dtype=wp.int32)

    def render_rgb(self) -> torch.Tensor:
        """Return this instant's normalized eye RGB in a Torch-owned CUDA buffer."""
        if self._sim.mjw_model is not self._model:
            raise RuntimeError(
                "The simulation model was recompiled. Recreate the eye sensor."
            )
        live = self._sim.mjw_data
        data = self._render_data
        # Honor the Warp producer and make subsequent simulation steps wait for
        # the state snapshot. Using the consumer's stream also orders Torch pooling.
        stream = wp.stream_from_torch(torch.cuda.current_stream(self._device))
        with wp.ScopedStream(stream, sync_enter=True, sync_exit=True):
            for src, dst in (
                (live.qpos, data.qpos),
                (live.mocap_pos, data.mocap_pos),
                (live.mocap_quat, data.mocap_quat),
            ):
                if dst.size:
                    wp.copy(dst, src)
            update_render_geometry_gpu(self._model, data)
            mjw.refit_bvh(self._model, data, self._context)
            mjw.render(self._model, data, self._context)
            rgb = torch.empty(self._shape, dtype=torch.float32, device=self._device)
            get_rgb_selected_worlds_and_cameras(
                self._context,
                self._world_ids,
                self._eye_slots,
                wp.from_torch(rgb, dtype=wp.vec3f),
            )
        return rgb

    def observe(self) -> torch.Tensor:
        """Return (worlds, 2, ommatidia, 2) with the simulator's float32 dtype."""
        return self._retina.pool(self.render_rgb()).float()
