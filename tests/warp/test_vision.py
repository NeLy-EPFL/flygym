"""Tests for ray-traced vision (`fly.add_vision(render_method="raytrace")`)."""

import os

import mujoco as mj
import numpy as np
import pytest

pytest.importorskip("warp", reason="warp-lang not installed")
pytest.importorskip("mujoco_warp", reason="mujoco_warp not installed")

import warp as wp

from flygym.anatomy import AxisOrder, BodySegment, JointPreset, Skeleton
from flygym.compose import (
    FlatGroundWorld,
    FlyBody,
    KinematicPosePreset,
    MusculoskeletalFly,
    MusculoskeletalWorld,
    NeuroMechFly,
    TetheredWorld,
)
from flygym.simulation import Simulation
from flygym.utils.math import Rotation3D
from flygym.warp import GPUSimulation

pytestmark = pytest.mark.warp

FLY_POSITION = np.array([0.0, 0.0, 1.5])
EYES = ("l_eye", "r_eye")
# An ommatidium that looks to the side, past the legs
TARGET_OMMATIDIUM = 300


def make_fly(name="fly", eye_map="hexagonal", **vision_options):
    fly = NeuroMechFly(name=name, eye_map=eye_map)
    fly.add_joints(
        Skeleton(
            axis_order=AxisOrder.YAW_PITCH_ROLL,
            joint_preset=JointPreset.ALL_BIOLOGICAL,
        ),
        neutral_pose=KinematicPosePreset.NEUTRAL_FREE,
    )
    fly.add_vision(render_method="raytrace", **vision_options)
    return fly


def make_world(fly, world_class=FlatGroundWorld):
    world = world_class()
    world.add_fly(fly, FLY_POSITION, Rotation3D("quat", [1, 0, 0, 0]))
    return world


def get_lenses_in_world_frame():
    """Lens positions and optical axes of both eyes, read directly from the eye map."""
    eyemap = pytest.importorskip("flygym_zhao2025_eyemap")
    world = make_world(make_fly(eye_map="zhao2025"))
    # Keep the eye bodies in the compiled model
    world.mjcf_root.compiler.fusestatic = False
    sim = Simulation(world)
    sim.reset()
    lens_table = eyemap.load()
    lenses = []
    for eye in EYES:
        body = sim.mj_data.body(sim.fly.bodyseg_to_mjcfbody[BodySegment(eye)].name)
        rotation = body.xmat.reshape(3, 3)
        positions = body.xpos + lens_table[f"{eye}/lens"] @ rotation.T
        lenses.append((positions, lens_table[f"{eye}/axis"] @ rotation.T))
    return lenses


@pytest.fixture(scope="module")
def lenses():
    return get_lenses_in_world_frame()


def add_target(root, lens_position, optical_axis, distance, radius_deg):
    """Add a glowing disc of the given angular radius, centered on an optical axis."""
    root.add_material(name="glow", rgba=[1, 1, 1, 1], emission=1, specular=0)
    quat = np.zeros(4)
    mj.mju_quatZ2Vec(quat, optical_axis)
    root.worldbody.add_geom(
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        size=[distance * np.tan(np.radians(radius_deg)), 1e-3, 0],
        pos=lens_position + distance * optical_axis,
        quat=quat,
        material="glow",
        contype=0,
        conaffinity=0,
    )


def make_zhao2025_fly():
    pytest.importorskip("flygym_zhao2025_eyemap")
    return NeuroMechFly(eye_map="zhao2025")


def set_sky_color(world, rgb):
    for texture in world.mjcf_root.textures:
        if texture.type == mj.mjtTexture.mjTEXTURE_SKYBOX:
            texture.rgb1 = texture.rgb2 = rgb


@pytest.mark.parametrize("eye_id", [0, 1])
# At 0.5 mm, a ray from the eye camera instead of the lens would miss the target
@pytest.mark.parametrize("distance", [0.5, 5.0])
@pytest.mark.parametrize("radius_deg, fwhm", [(2.5, 5.0), (2.5, 8.0), (4.0, 5.0)])
def test_raytrace_target_response_matches_theory(
    lenses, eye_id, distance, radius_deg, fwhm
):
    """A disc around the optical axis covers a known fraction of the Gaussian."""
    positions, axes = lenses[eye_id]
    fly = make_fly(eye_map="zhao2025", rays_per_ommatidia=256, ommatidia_fwhm=fwhm)
    world = make_world(fly, TetheredWorld)  # no floor
    set_sky_color(world, [0, 0, 0])
    add_target(
        world.mjcf_root,
        positions[TARGET_OMMATIDIUM],
        axes[TARGET_OMMATIDIUM],
        distance,
        radius_deg,
    )
    sim = Simulation(world)
    sim.reset()
    readouts = sim.get_ommatidia_readouts(fly.name)

    expected = 1 - 0.5 ** ((2 * radius_deg / fwhm) ** 2)
    actual = readouts[eye_id, TARGET_OMMATIDIUM].max()
    np.testing.assert_allclose(actual, expected, atol=0.02)


def test_raytrace_reads_channel_of_ommatidium_type(lenses):
    """Yellow ommatidia read green (channel 0) and pale ones blue (channel 1)."""
    fly = make_fly(eye_map="zhao2025", rays_per_ommatidia=4)
    world = make_world(fly)
    set_sky_color(world, [0, 0.2, 0.8])
    sim = Simulation(world)
    sim.reset()
    readouts = sim.get_ommatidia_readouts(fly.name)
    assert readouts.dtype == np.float32
    assert readouts.shape == (2, 857, 2)

    is_pale = sim.retina.pale_type_mask.astype(bool)
    for eye_id, (_, axes) in enumerate(lenses):
        looks_up = axes[:, 2] > 0.7
        for mask, channel, color in ((~is_pale, 0, 0.2), (is_pale, 1, 0.8)):
            np.testing.assert_allclose(
                readouts[eye_id, looks_up & mask, channel], color, atol=0.01
            )
            assert (readouts[eye_id, mask, 1 - channel] == 0).all()


@pytest.mark.skipif(
    os.environ.get("SKIP_RENDERING_TESTS") == "1",
    reason="SKIP_RENDERING_TESTS=1 (eg. headless GL unavailable on this CI runner)",
)
@pytest.mark.parametrize(
    "make_model",
    [
        pytest.param(NeuroMechFly, id="rev2026"),
        pytest.param(
            lambda: NeuroMechFly(body_version="wangchen2023"), id="wangchen2023"
        ),
        pytest.param(FlyBody, id="flybody"),
        pytest.param(MusculoskeletalFly, id="musculoskeletal"),
        pytest.param(make_zhao2025_fly, id="zhao2025"),
    ],
)
def test_raytrace_and_camera_agree(make_model):
    readouts, images = {}, {}
    for render_method in ("camera", "raytrace"):
        fly = make_model()
        fly.add_vision(render_method=render_method)
        if isinstance(fly, MusculoskeletalFly):
            world = MusculoskeletalWorld(fly)
        else:
            world = make_world(fly)
        sim = Simulation(world)
        # OpenGL interpolates highlights between vertices, which blurs them
        sim.mj_model.mat_specular[:] = 0
        sim.mj_model.vis.headlight.specular[:] = 0
        sim.reset()
        readouts[render_method] = sim.get_ommatidia_readouts(fly.name)
        images[render_method] = sim.get_raw_vision(fly.name)
        sim.close()
    difference = np.abs(readouts["raytrace"] - readouts["camera"]).max(axis=-1)
    assert difference.mean() < 0.02

    assert images["raytrace"].shape == images["camera"].shape
    assert images["raytrace"].dtype == images["camera"].dtype == np.uint8
    difference = np.abs(images["raytrace"].astype(int) - images["camera"])
    assert difference.mean() / 255 < 0.02


def test_readouts_are_deterministic_and_follow_the_fly():
    fly = make_fly(rays_per_ommatidia=16)
    sim = Simulation(make_world(fly))
    sim.reset()
    before = sim.get_ommatidia_readouts(fly.name)
    np.testing.assert_array_equal(sim.get_ommatidia_readouts(fly.name), before)

    # Turn the fly upside down: the eyes now see the floor above
    sim.mj_data.qpos[3:7] = [0, 1, 0, 0]
    sim.forward()
    assert np.abs(sim.get_ommatidia_readouts(fly.name) - before).mean() > 0.2


def test_gpu_simulation_matches_simulation():
    """Each world is rendered from its own state, as in `Simulation`."""
    n_worlds = 3
    fly = make_fly(rays_per_ommatidia=16)
    gpu_sim = GPUSimulation(make_world(fly), n_worlds=n_worlds)
    gpu_sim.reset()
    qpos = gpu_sim.mjw_data.qpos.numpy()
    for i in range(n_worlds):
        qpos[i, 3:7] = [np.cos(0.4 * i), np.sin(0.4 * i), 0, 0]
    gpu_sim.set_state(qpos=qpos)
    gpu_sim.forward()
    gpu_readouts = gpu_sim.get_ommatidia_readouts(fly.name)
    gpu_images = gpu_sim.get_raw_vision(fly.name).numpy()
    assert isinstance(gpu_readouts, wp.array)
    assert gpu_readouts.shape == (n_worlds, 2, 721, 2)

    sim = Simulation(make_world(make_fly(rays_per_ommatidia=16)))
    for i in range(n_worlds):
        sim.mj_data.qpos[:] = qpos[i]
        sim.forward()
        readouts = sim.get_ommatidia_readouts(fly.name)
        # float32 poses can move a ray across an edge
        assert np.abs(gpu_readouts.numpy()[i] - readouts).mean() < 1e-3
        images = sim.get_raw_vision(fly.name).astype(int)
        assert np.abs(gpu_images[i] - images).mean() / 255 < 1e-3


def test_two_flies_have_their_own_readouts():
    flies = [make_fly(name, rays_per_ommatidia=4) for name in ("a", "b")]
    world = make_world(flies[0])
    world.add_fly(flies[1], [5, 0, 1.5], Rotation3D("quat", [0, 1, 0, 0]))
    sim = Simulation(world)
    sim.reset()
    upright, upside_down = [sim.get_ommatidia_readouts(f.name) for f in flies]
    assert np.abs(upright - upside_down).mean() > 0.2


def test_flies_with_different_options_raise():
    flies = [make_fly("a"), make_fly("b", ommatidia_fwhm=8.0)]
    world = make_world(flies[0])
    world.add_fly(flies[1], [5, 0, 1.5], Rotation3D("quat", [1, 0, 0, 0]))
    sim = Simulation(world)
    sim.reset()
    sim.get_ommatidia_readouts("a")
    with pytest.raises(ValueError, match="different"):
        sim.get_ommatidia_readouts("b")


def test_gpu_simulation_rejects_camera_vision():
    fly = NeuroMechFly()
    fly.add_vision()
    sim = GPUSimulation(make_world(fly), n_worlds=2)
    with pytest.raises(NotImplementedError, match="raytrace"):
        sim.get_ommatidia_readouts(fly.name)
    with pytest.raises(NotImplementedError, match="raytrace"):
        sim.get_raw_vision(fly.name)


def test_gpu_batch_renderer_can_skip_eye_cameras():
    """Rendering a subset of the cameras gives the same frames as rendering all."""
    fly = make_fly()
    tracking_camera = fly.add_tracking_camera()
    right_eye_camera = fly.eyecameraname_to_mjcfcamera["r_eye_cam"]
    sim = GPUSimulation(make_world(fly), n_worlds=2)
    sim.reset()

    def render(cameras):
        renderer = sim.set_renderer(
            cameras,
            camera_res=(60, 80),
            use_gpu_batch_rendering=True,
            render_rgb=True,
            render_depth=False,
        )
        renderer.render_as_needed(sim.mjw_data)
        return renderer._frames[0].numpy()

    both = render([tracking_camera, right_eye_camera])
    assert np.abs(both[:, 0] - both[:, 1]).mean() > 0.01
    np.testing.assert_array_equal(render(tracking_camera)[:, 0], both[:, 0])
    np.testing.assert_array_equal(render(right_eye_camera)[:, 0], both[:, 1])
