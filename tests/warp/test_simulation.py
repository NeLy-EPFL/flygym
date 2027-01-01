"""Tests for flygym.warp.simulation.GPUSimulation."""

import os
import warnings
import pytest
import numpy as np
import mujoco as mj

# These tests require the optional warp (GPU) extra; tag them so they can be
# excluded with ``-m "not warp"``, and skip the whole module if warp is absent.
pytestmark = pytest.mark.warp
wp = pytest.importorskip("warp")

from flygym.anatomy import (
    Skeleton,
    JointPreset,
    ActuatedDOFPreset,
    AxisOrder,
)
from flygym.compose import (
    NeuroMechFly,
    ActuatorType,
    FlatGroundWorld,
    KinematicPosePreset,
)
from flygym.utils.math import Rotation3D
from flygym.simulation import Simulation
from flygym.warp import GPUSimulation
from flygym.warp.rendering import WarpCPURenderer


# ==============================================================================
# Module-scoped simulation fixture
# ==============================================================================


@pytest.fixture(scope="module")
def gpu_bundle(gpu_sim_factory):
    """GPUSimulation with 4 worlds, reset to keyframe 0."""
    sim, fly, cam = gpu_sim_factory(n_worlds=4, fly_name="sim_test_fly")
    sim.reset()
    yield sim, fly, cam


@pytest.fixture(scope="module")
def gpu_bundle_with_joint_sites(gpu_sim_factory):
    """GPUSimulation with joint sites added to the fly."""
    sim, fly, cam = gpu_sim_factory(
        n_worlds=4, fly_name="sim_sites_test_fly", add_joint_sites=True
    )
    sim.reset()
    yield sim, fly, cam


# ==============================================================================
# Construction
# ==============================================================================


class TestGPUSimulationConstruction:
    def test_n_worlds_attribute(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        assert sim.n_worlds == 4

    def test_mjw_model_and_data_present(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        assert sim.mjw_model is not None
        assert sim.mjw_data is not None

    def test_initial_time_is_zero(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        sim.reset()
        assert sim.time == pytest.approx(0.0)

    def test_initial_step_counter_is_zero(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        sim.reset()
        assert sim._curr_step == 0

    def test_different_n_worlds(self, gpu_sim_factory):
        """GPUSimulation should accept any positive n_worlds value."""
        sim, fly, cam = gpu_sim_factory(n_worlds=8, fly_name="multi_fly")
        assert sim.n_worlds == 8

    def test_noslip_is_opt_in(self, gpu_sim_factory):
        sim, fly, cam = gpu_sim_factory(n_worlds=2, fly_name="noslip_fly")
        assert sim.mjw_model.opt.noslip_iterations == 0

        world = sim.world
        world.mjcf_root.option.noslip_iterations = 5
        sim = GPUSimulation(world, n_worlds=2, enable_noslip=True)
        assert sim.mjw_model.opt.noslip_iterations == 5

        with pytest.warns(UserWarning, match="NoSlip"):
            sim = GPUSimulation(world, n_worlds=2)
        assert sim.mjw_model.opt.noslip_iterations == 0

    def test_noslip_stops_feet_from_creeping(self, gpu_sim_factory):
        """On a slope, adhering feet slowly slide unless NoSlip is enabled."""
        sim, fly, cam = gpu_sim_factory(n_worlds=1, fly_name="slope_fly")
        world = sim.world
        slope = np.radians(20)
        world.mjcf_root.option.gravity = [
            -9810 * np.sin(slope),
            0,
            -9810 * np.cos(slope),
        ]
        creep = {}
        for enable_noslip in (True, False):
            world.mjcf_root.option.noslip_iterations = 5
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sim = GPUSimulation(world, n_worlds=1, enable_noslip=enable_noslip)
            sim.reset()
            sim.set_leg_adhesion_states(fly.name, np.ones((1, 6), dtype=np.float32))
            positions = []
            for _ in range(2):
                for _ in range(1000):
                    sim.step()
                positions.append(sim.mjw_data.qpos.numpy()[0, :2])
            creep[enable_noslip] = np.linalg.norm(positions[1] - positions[0])
        assert creep[True] < 0.2 * creep[False]

    @pytest.mark.skipif(
        os.environ.get("SKIP_RENDERING_TESTS") == "1",
        reason="SKIP_RENDERING_TESTS=1 (eg. headless GL unavailable on this CI runner)",
    )
    def test_option_overrides_survive_recompilation(self):
        """GPU batch rendering recompiles the model, which must keep the overrides."""
        fly = NeuroMechFly(name="override_fly")
        fly.colorize()  # adds textures, which are removed for GPU batch rendering
        cam = fly.add_tracking_camera()
        world = FlatGroundWorld()
        world.add_fly(fly, [0, 0, 0.8], Rotation3D("quat", [1, 0, 0, 0]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sim = GPUSimulation(world, n_worlds=2, timestep=5e-4, integrator="discrete")
            old_model = sim.mj_model
            sim.set_renderer(cam, use_gpu_batch_rendering=True)
        assert sim.mj_model is not old_model
        for model in (sim.mj_model, sim.mjw_model):
            assert model.opt.integrator == mj.mjtIntegrator.mjINT_DISCRETE
            assert model.opt.enableflags & mj.mjtEnableBit.mjENBL_PRIMALNOSLIP
        assert sim.timestep == 5e-4
        sim.reset()
        for _ in range(10):
            sim.step()
        assert np.isfinite(sim.mjw_data.qpos.numpy()).all()


# ==============================================================================
# Step and time
# ==============================================================================


class TestStep:
    def test_step_advances_time(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        sim.reset()
        t0 = sim.time
        sim.step()
        assert sim.time > t0

    def test_step_advances_by_roughly_one_timestep(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        sim.reset()
        sim.step()
        expected_dt = sim.mj_model.opt.timestep
        assert sim.time == pytest.approx(expected_dt, rel=1e-4)

    def test_multiple_steps_accumulate(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        sim.reset()
        n = 10
        for _ in range(n):
            sim.step()
        expected = n * sim.mj_model.opt.timestep
        assert sim.time == pytest.approx(expected, rel=1e-3)

    def test_step_with_profile_increments_counter(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        sim.reset()
        sim.step_with_profile()
        assert sim._curr_step == 1

    def test_step_with_profile_accumulates_physics_time(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        sim.reset()
        sim.step_with_profile()
        assert sim._total_physics_time_ns > 0


# ==============================================================================
# Reset
# ==============================================================================


class TestReset:
    def test_reset_restores_time_to_zero(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        for _ in range(5):
            sim.step()
        sim.reset()
        assert sim.time == pytest.approx(0.0)

    def test_reset_clears_step_counter(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        sim.step_with_profile()
        sim.step_with_profile()
        sim.reset()
        assert sim._curr_step == 0

    def test_reset_clears_physics_time(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        sim.step_with_profile()
        sim.reset()
        assert sim._total_physics_time_ns == 0

    def test_reset_does_not_reallocate_gpu_structs(self, gpu_bundle):
        """reset() should reset mjw_data in place, not rebuild it from scratch."""
        sim, fly, cam = gpu_bundle
        mjw_model_before = sim.mjw_model
        mjw_data_before = sim.mjw_data
        sim.step()
        sim.reset()
        assert sim.mjw_model is mjw_model_before
        assert sim.mjw_data is mjw_data_before

    def test_reset_restores_joint_angles_without_a_subsequent_step(self, gpu_bundle):
        """State fields (qpos, ...) are restored by reset() itself, since
        `mjw.reset_data_keyframe` writes them directly, no step() needed."""
        sim, fly, cam = gpu_bundle
        sim.reset()
        baseline = sim.get_joint_angles(fly.name).numpy().copy()

        # Drive the position actuators away from the neutral pose so stepping
        # actually moves the joints (they'd otherwise be held at neutral).
        displaced = baseline + 0.3
        sim.set_actuator_inputs(fly.name, ActuatorType.POSITION, displaced)
        for _ in range(20):
            sim.step()
        moved = sim.get_joint_angles(fly.name).numpy()
        assert not np.allclose(moved, baseline, atol=1e-3)

        sim.reset()
        restored = sim.get_joint_angles(fly.name).numpy()
        np.testing.assert_allclose(restored, baseline, atol=1e-5)

    def test_body_positions_correct_immediately_after_reset(self, gpu_bundle):
        """reset() recomputes derived quantities, so body positions read right
        after it (before any step()) match the reset state, not the stale state
        from before the reset."""
        sim, fly, cam = gpu_bundle
        sim.reset()
        for _ in range(20):
            sim.step()
        sim.reset()
        gpu_positions = sim.get_body_positions(fly.name).numpy()

        mj.mj_resetDataKeyframe(sim.mj_model, sim.mj_data, sim._neutral_keyframe_id)
        mj.mj_forward(sim.mj_model, sim.mj_data)
        cpu_positions = Simulation.get_body_positions(sim, fly.name)
        for world_positions in gpu_positions:
            np.testing.assert_allclose(world_positions, cpu_positions, atol=1e-4)

    def test_body_poses_correct_after_reset_and_step(self, gpu_bundle):
        """After reset() and a step, derived kinematic quantities match the CPU
        reference. This includes segments fused into their parent by `fusestatic`."""
        sim, fly, cam = gpu_bundle
        for _ in range(20):
            sim.step()
        sim.reset()
        sim.step()
        gpu_positions = sim.get_body_positions(fly.name).numpy()
        gpu_rotations = sim.get_body_rotations(fly.name).numpy()

        mj.mj_resetDataKeyframe(sim.mj_model, sim.mj_data, sim._neutral_keyframe_id)
        mj.mj_step(sim.mj_model, sim.mj_data)
        # Use the CPU implementation of the getters on the CPU-side `mj_data`
        cpu_positions = Simulation.get_body_positions(sim, fly.name)
        cpu_rotations = Simulation.get_body_rotations(sim, fly.name)

        for world_positions, world_rotations in zip(gpu_positions, gpu_rotations):
            np.testing.assert_allclose(world_positions, cpu_positions, atol=1e-4)
            np.testing.assert_allclose(world_rotations, cpu_rotations, atol=1e-4)

    def test_reset_restores_qpos_to_neutral_keyframe(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        for _ in range(5):
            sim.step()
        sim.reset()
        expected = np.tile(
            sim.mj_model.key_qpos[sim._neutral_keyframe_id], (sim.n_worlds, 1)
        )
        np.testing.assert_allclose(sim.mjw_data.qpos.numpy(), expected, atol=1e-5)


# ==============================================================================
# State queries
# ==============================================================================


class TestStateQueries:
    def test_get_joint_angles_shape(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        sim.reset()
        angles = sim.get_joint_angles(fly.name)
        assert isinstance(angles, wp.array)
        assert angles.shape[0] == sim.n_worlds
        assert angles.ndim == 2

    def test_get_joint_velocities_shape(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        sim.reset()
        vels = sim.get_joint_velocities(fly.name)
        assert isinstance(vels, wp.array)
        assert vels.shape[0] == sim.n_worlds
        assert vels.ndim == 2

    def test_joint_angles_and_velocities_have_same_dof_count(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        angles = sim.get_joint_angles(fly.name)
        vels = sim.get_joint_velocities(fly.name)
        assert angles.shape[1] == vels.shape[1]

    def test_get_body_positions_shape(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        sim.reset()
        bpos = sim.get_body_positions(fly.name)
        assert isinstance(bpos, wp.array)
        assert bpos.shape[0] == sim.n_worlds
        assert bpos.shape[2] == 3

    def test_get_body_rotations_shape(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        sim.reset()
        brots = sim.get_body_rotations(fly.name)
        assert isinstance(brots, wp.array)
        assert brots.shape[0] == sim.n_worlds
        assert brots.shape[2] == 4

    def test_body_positions_and_rotations_same_n_bodies(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        bpos = sim.get_body_positions(fly.name)
        brots = sim.get_body_rotations(fly.name)
        assert bpos.shape[1] == brots.shape[1]

    def test_body_rotations_are_unit_quaternions(self, gpu_bundle):
        """All quaternions returned by get_body_rotations should have unit norm."""
        sim, fly, cam = gpu_bundle
        sim.reset()
        brots = sim.get_body_rotations(fly.name).numpy()
        norms = np.linalg.norm(brots, axis=2)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_time_returns_float(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        assert isinstance(sim.time, float)


class TestSiteStateQueries:
    def test_get_site_positions_shape(self, gpu_bundle_with_joint_sites):
        sim, fly, cam = gpu_bundle_with_joint_sites
        sim.reset()
        sim.step()
        spos = sim.get_site_positions(fly.name)
        assert isinstance(spos, wp.array)
        assert spos.shape[0] == sim.n_worlds
        assert spos.shape[2] == 3

    def test_site_positions_match_site_count(self, gpu_bundle_with_joint_sites):
        sim, fly, cam = gpu_bundle_with_joint_sites
        sim.reset()
        spos = sim.get_site_positions(fly.name)
        assert spos.shape[1] == len(fly.get_sites_order())

    def test_world0_matches_cpu_site_xpos(self, gpu_bundle_with_joint_sites):
        sim, fly, cam = gpu_bundle_with_joint_sites
        sim.reset()
        sim.step()
        gpu_site_xpos = sim.get_site_positions(fly.name).numpy()[0]

        # Reset + step the CPU reference the same way as the GPU worlds.
        mj.mj_resetDataKeyframe(sim.mj_model, sim.mj_data, sim._neutral_keyframe_id)
        mj.mj_step(sim.mj_model, sim.mj_data)
        cpu_site_xpos = sim.mj_data.site_xpos[sim._internal_siteids_by_fly[fly.name], :]

        np.testing.assert_allclose(gpu_site_xpos, cpu_site_xpos, atol=1e-4)


# ==============================================================================
# Control inputs
# ==============================================================================


class TestControlInputs:
    def test_set_actuator_inputs_numpy(self, gpu_bundle):
        """set_actuator_inputs should accept numpy arrays without error."""
        sim, fly, cam = gpu_bundle
        sim.reset()
        n_dofs = sim.get_joint_angles(fly.name).shape[1]
        inputs = np.zeros((sim.n_worlds, n_dofs), dtype=np.float32)
        sim.set_actuator_inputs(fly.name, ActuatorType.POSITION, inputs)

    def test_set_actuator_inputs_warp(self, gpu_bundle):
        """set_actuator_inputs should also accept warp arrays."""
        sim, fly, cam = gpu_bundle
        sim.reset()
        n_dofs = sim.get_joint_angles(fly.name).shape[1]
        inputs = wp.zeros((sim.n_worlds, n_dofs), dtype=wp.float32)
        sim.set_actuator_inputs(fly.name, ActuatorType.POSITION, inputs)

    def test_set_leg_adhesion_states_numpy(self, gpu_bundle):
        """set_leg_adhesion_states should accept numpy arrays."""
        sim, fly, cam = gpu_bundle
        sim.reset()
        adhesion = np.ones((sim.n_worlds, 6), dtype=np.float32)
        sim.set_leg_adhesion_states(fly.name, adhesion)

    def test_set_leg_adhesion_states_warp(self, gpu_bundle):
        """set_leg_adhesion_states should also accept warp arrays."""
        sim, fly, cam = gpu_bundle
        sim.reset()
        adhesion = wp.ones((sim.n_worlds, 6), dtype=wp.float32)
        sim.set_leg_adhesion_states(fly.name, adhesion)

    def test_control_inputs_affect_joint_angles(self, gpu_bundle):
        """Driving joints toward a different target should change their angles."""
        sim, fly, cam = gpu_bundle
        sim.reset()
        n_dofs = sim.get_joint_angles(fly.name).shape[1]
        angles_neutral = sim.get_joint_angles(fly.name).numpy().copy()

        zero_inputs = np.zeros((sim.n_worlds, n_dofs), dtype=np.float32)
        sim.set_actuator_inputs(fly.name, ActuatorType.POSITION, zero_inputs)
        for _ in range(50):
            sim.step()

        angles_driven = sim.get_joint_angles(fly.name).numpy()
        assert not np.allclose(angles_neutral, angles_driven, atol=1e-4)


# ==============================================================================
# Warmup
# ==============================================================================


class TestWarmup:
    def test_warmup_advances_time(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        sim.reset()
        sim.warmup(duration_s=0.001)
        assert sim.time > 0.0

    def test_warmup_default_duration(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        sim.reset()
        sim.warmup(duration_s=0.001)
        assert sim.time > 0.0


# ==============================================================================
# Renderer attachment and performance report
# ==============================================================================


class TestSetRenderer:
    def test_set_renderer_returns_warp_cpu_renderer(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        sim.reset()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            renderer = sim.set_renderer(
                cam,
                camera_res=(64, 64),
                worlds=[0, 1],
                use_gpu_batch_rendering=False,
            )
        assert isinstance(renderer, WarpCPURenderer)

    def test_set_renderer_world_ids(self, gpu_bundle):
        sim, fly, cam = gpu_bundle
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            renderer = sim.set_renderer(
                cam,
                camera_res=(64, 64),
                worlds=[0, 2],
                use_gpu_batch_rendering=False,
            )
        assert renderer.world_ids == [0, 2]

    def test_print_performance_report(self, gpu_bundle, capsys):
        """print_performance_report should produce tabular output after profiled steps."""
        sim, fly, cam = gpu_bundle
        sim.reset()
        for _ in range(10):
            sim.step_with_profile()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sim.set_renderer(
                cam,
                camera_res=(64, 64),
                worlds=[0],
                use_gpu_batch_rendering=False,
            )
        sim.print_performance_report()
        captured = capsys.readouterr()
        assert "PERFORMANCE" in captured.out
