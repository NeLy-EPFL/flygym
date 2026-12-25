"""Live GPU eye observations at reset and after a scene change."""

import numpy as np
import pytest

pytestmark = pytest.mark.warp


def test_observe_after_reset_and_step(neutral_pose, skeleton_ypr, monkeypatch):
    wp = pytest.importorskip("warp")
    torch = pytest.importorskip("torch")
    if not (wp.is_cuda_available() and torch.cuda.is_available()):
        pytest.skip("requires CUDA in both Warp and PyTorch")
    pytest.importorskip("mujoco_warp")

    import mujoco as mj

    from flygym.compose import NeuroMechFly, TetheredWorld
    from flygym.utils.math import Rotation3D
    from flygym.vision.retina import Retina
    from flygym.warp import GPUSimulation
    from flygym.warp.device_vision import WarpEyeSensor

    fly = NeuroMechFly(name="vision_smoke")
    fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
    fly.add_vision(draw_sensor_markers=True)
    world = TetheredWorld()
    spec = world.mjcf_root
    spec.worldbody.add_camera(name="scene_camera")
    # Emissive cues keep the color checks independent of scene lighting.
    for name, rgba in [("left_cue", [0, 1, 0, 1]), ("right_cue", [0, 0, 1, 1])]:
        spec.add_material(name=name, rgba=rgba, emission=1, specular=0)
        body = spec.worldbody.add_body(name=name, mocap=True, pos=[0, 0, -100])
        body.add_geom(
            type=mj.mjtGeom.mjGEOM_SPHERE,
            size=[1.5, 0, 0],
            material=name,
            group=0,
            contype=0,
            conaffinity=0,
        )
    world.add_fly(fly, [0, 0, 1.5], Rotation3D("quat", [1, 0, 0, 0]))
    sim = GPUSimulation(world, n_worlds=1)
    sim.reset()
    sensor = WarpEyeSensor(sim, fly.name)
    initial = sensor.observe().clone()
    retina = Retina()
    assert initial.is_cuda and initial.dtype == torch.float32
    assert initial.shape == (1, 2, retina.num_ommatidia_per_eye, 2)

    # Use the independently named MuJoCo camera transforms at the reset pose
    # for positioning the test targets only. Each camera looks down local -Z.
    model = sim.mj_model
    mj.mj_forward(model, sim.mj_data)
    positions = sim.mjw_data.mocap_pos.numpy()
    for side, cue in [("l", "left_cue"), ("r", "right_cue")]:
        eye_id = model.camera(f"{fly.name}/{side}_eye_cam_camera").id
        assert model.camera("scene_camera").id < eye_id
        mocap_id = model.body_mocapid[model.body(cue).id]
        direction = -sim.mj_data.cam_xmat[eye_id].reshape(3, 3)[:, 2]
        positions[0, mocap_id] = sim.mj_data.cam_xpos[eye_id] + 4 * direction
    sim.mjw_data.mocap_pos.assign(positions)
    sim.step()

    # Keep the exact device buffer used by observe() for this one call.
    rendered = []
    render_rgb = sensor.render_rgb

    def capture_rgb():
        rgb = render_rgb()
        rendered.append(rgb)
        return rgb

    with monkeypatch.context() as patch:
        patch.setattr(sensor, "render_rgb", capture_rgb)
        after_step = sensor.observe()
    assert after_step.is_cuda and after_step.dtype == torch.float32

    # Only the oracle assertions need a host copy.
    (rgb,) = rendered
    assert rgb.is_cuda and rgb.dtype == torch.float32
    assert rgb.shape == (1, 2, retina.nrows, retina.ncols, 3)
    frames = rgb[0].mul(255).to(torch.uint8).cpu().numpy()
    y, x = retina.nrows // 2, retina.ncols // 2
    centers = frames[:, y - 2 : y + 3, x - 2 : x + 3].mean(axis=(1, 2))
    assert centers[0, 1] > centers[0, 2] + 100  # left sees green
    assert centers[1, 2] > centers[1, 1] + 100  # right sees blue
    expected = np.stack([retina.fisheye_image_to_hex_pxls(img) for img in frames])
    np.testing.assert_allclose(
        after_step[0].cpu().numpy(), expected, rtol=0, atol=np.finfo(np.float32).eps
    )
    for eye, channel in [(0, 0), (1, 1)]:
        increase = after_step[0, eye, :, channel] - initial[0, eye, :, channel]
        assert increase.max().item() > 0.1

    sim.reset()
    torch.testing.assert_close(sensor.observe(), initial, rtol=0, atol=1e-7)
