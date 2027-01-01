"""Integration tests for flygym.simulation (Simulation)."""

import os

import pytest
import numpy as np
import mujoco as mj

from flygym.anatomy import (
    AxisOrder,
    JointPreset,
    ActuatedDOFPreset,
    Skeleton,
    LEGS,
    ALL_SEGMENT_NAMES,
    AnatomicalJoint,
    BodySegment,
    FusedTrochanterFemurJointPreset,
)
from flygym.compose.fly import (
    FlyBody,
    NeuroMechFly,
    NeuroMechFlyWithSeparateTrochanterFemur,
    ActuatorType,
)
from flygym.compose.world import TetheredWorld, FlatGroundWorld
from flygym.compose.physics import ContactParams
from flygym.utils.math import Rotation3D
from flygym.simulation import Simulation


# ==============================================================================
# Simulation construction
# ==============================================================================


class TestSimulationConstruction:
    def test_construction_succeeds(self, simulation):
        assert simulation is not None

    def test_world_empty_raises(self):
        world = TetheredWorld(name="emptyworld")
        with pytest.raises(ValueError, match="at least one fly"):
            Simulation(world)

    def test_discrete_integrator(self, flat_world_with_fly):
        sim = Simulation(flat_world_with_fly, timestep=5e-4, integrator="discrete")
        assert sim.timestep == 5e-4
        assert sim.mj_model.opt.integrator == mj.mjtIntegrator.mjINT_DISCRETE
        assert sim.mj_model.opt.enableflags & mj.mjtEnableBit.mjENBL_PRIMALNOSLIP

    def test_unknown_integrator_raises(self, flat_world_with_fly):
        with pytest.raises(ValueError, match="Unknown integrator"):
            Simulation(flat_world_with_fly, integrator="euler")

    def test_time_starts_at_zero_after_reset(self, simulation):
        simulation.reset()
        assert simulation.time == pytest.approx(0.0)

    def test_mj_model_accessible(self, simulation):

        assert isinstance(simulation.mj_model, mj.MjModel)

    def test_mj_data_accessible(self, simulation):

        assert isinstance(simulation.mj_data, mj.MjData)


# ==============================================================================
# Step and time
# ==============================================================================


class TestSimulationStep:
    def test_step_advances_time(self, simulation):
        simulation.reset()
        dt = simulation.mj_model.opt.timestep
        simulation.step()
        assert simulation.time == pytest.approx(dt, rel=1e-6)

    def test_multiple_steps(self, simulation):
        simulation.reset()
        dt = simulation.mj_model.opt.timestep
        n = 10
        for _ in range(n):
            simulation.step()
        assert simulation.time == pytest.approx(n * dt, rel=1e-6)

    def test_reset_resets_time(self, simulation):
        simulation.reset()
        for _ in range(5):
            simulation.step()
        simulation.reset()
        assert simulation.time == pytest.approx(0.0)

    def test_reset_recomputes_derived_quantities(self, simulation):
        simulation.reset()
        for _ in range(5):
            simulation.step()
        simulation.reset()
        xpos_after_reset = simulation.mj_data.xpos.copy()
        mj.mj_forward(simulation.mj_model, simulation.mj_data)
        np.testing.assert_allclose(xpos_after_reset, simulation.mj_data.xpos)
        assert np.abs(xpos_after_reset[1:]).max() > 0


# ==============================================================================
# get_joint_angles
# ==============================================================================


class TestGetJointAngles:
    def test_returns_array(self, simulation, fly_with_adhesion, skeleton_ypr):
        simulation.reset()
        angles = simulation.get_joint_angles(fly_with_adhesion.name)
        assert isinstance(angles, np.ndarray)

    def test_correct_length(self, simulation, fly_with_adhesion, skeleton_ypr):
        simulation.reset()
        angles = simulation.get_joint_angles(fly_with_adhesion.name)
        expected_n = len(list(skeleton_ypr.iter_jointdofs()))
        assert len(angles) == expected_n

    def test_at_neutral_angles_close_to_neutral_pose(
        self, simulation, fly_with_adhesion, neutral_pose, skeleton_ypr
    ):
        """After reset the joint angles should roughly match the neutral pose."""
        simulation.reset()
        angles = simulation.get_joint_angles(fly_with_adhesion.name)
        neutral_lookup = neutral_pose.joint_angles_lookup_rad
        dof_order = list(skeleton_ypr.iter_jointdofs())
        for i, dof in enumerate(dof_order):
            if dof.name in neutral_lookup:
                expected = neutral_lookup[dof.name]
                assert angles[i] == pytest.approx(expected, abs=0.2), (
                    f"Joint {dof.name}: expected ~{expected:.3f} rad, got {angles[i]:.3f}"
                )


# ==============================================================================
# get_joint_velocities
# ==============================================================================


class TestGetJointVelocities:
    def test_returns_array(self, simulation, fly_with_adhesion):
        simulation.reset()
        vels = simulation.get_joint_velocities(fly_with_adhesion.name)
        assert isinstance(vels, np.ndarray)

    def test_correct_length(self, simulation, fly_with_adhesion, skeleton_ypr):
        simulation.reset()
        vels = simulation.get_joint_velocities(fly_with_adhesion.name)
        expected_n = len(list(skeleton_ypr.iter_jointdofs()))
        assert len(vels) == expected_n

    def test_velocities_near_zero_at_reset(self, simulation, fly_with_adhesion):
        simulation.reset()
        vels = simulation.get_joint_velocities(fly_with_adhesion.name)
        np.testing.assert_allclose(vels, 0.0, atol=1e-8)


# ==============================================================================
# get_body_positions
# ==============================================================================


class TestGetBodyPositions:
    def test_returns_2d_array(self, simulation, fly_with_adhesion):
        simulation.reset()
        pos = simulation.get_body_positions(fly_with_adhesion.name)
        assert pos.ndim == 2
        assert pos.shape[1] == 3

    def test_correct_number_of_bodies(self, simulation, fly_with_adhesion):
        simulation.reset()
        pos = simulation.get_body_positions(fly_with_adhesion.name)
        assert pos.shape[0] == len(ALL_SEGMENT_NAMES)

    def test_positions_correct_after_reset_and_step(
        self, simulation, fly_with_adhesion
    ):
        simulation.reset()
        simulation.step()
        pos = simulation.get_body_positions(fly_with_adhesion.name)
        assert not np.allclose(pos, 0.0)


# ==============================================================================
# get_body_rotations
# ==============================================================================


class TestGetBodyRotations:
    def test_returns_2d_array(self, simulation, fly_with_adhesion):
        simulation.reset()
        rots = simulation.get_body_rotations(fly_with_adhesion.name)
        assert rots.ndim == 2
        assert rots.shape[1] == 4  # quaternions

    def test_correct_number_of_bodies(self, simulation, fly_with_adhesion):
        simulation.reset()
        rots = simulation.get_body_rotations(fly_with_adhesion.name)
        assert rots.shape[0] == len(ALL_SEGMENT_NAMES)

    def test_quaternions_are_unit(self, simulation, fly_with_adhesion):
        # xquat is a derived quantity - only valid after at least one step/forward pass
        simulation.reset()
        simulation.step()
        rots = simulation.get_body_rotations(fly_with_adhesion.name)
        norms = np.linalg.norm(rots, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)


# ==============================================================================
# Body segments fused by `fusestatic`
# ==============================================================================


class TestFusedBodySegments:
    """Under the LEGS_ONLY preset, jointless segments (head, antennae, abdomen, ...)
    are fused into their parent by `fusestatic` and no longer exist in the compiled
    model. Their poses must still match those of a model compiled without fusion."""

    def test_some_segments_are_fused(self, simulation, fly_with_adhesion):

        fused = [
            body.name
            for body in fly_with_adhesion.bodyseg_to_mjcfbody.values()
            if mj.mj_name2id(simulation.mj_model, mj.mjtObj.mjOBJ_BODY, body.name) < 0
        ]
        assert "sim_fly/c_head" in fused

    def test_poses_match_unfused_model(self, simulation, fly_with_adhesion):

        simulation.reset()
        for _ in range(10):
            simulation.step()
        mj.mj_kinematics(simulation.mj_model, simulation.mj_data)

        spec = simulation.world.mjcf_root.copy()
        spec.compiler.fusestatic = False
        ref_model = spec.compile()
        ref_data = mj.MjData(ref_model)
        ref_data.qpos[:] = simulation.mj_data.qpos
        ref_data.mocap_pos[:] = simulation.mj_data.mocap_pos
        ref_data.mocap_quat[:] = simulation.mj_data.mocap_quat
        mj.mj_kinematics(ref_model, ref_data)
        ref_ids = [
            mj.mj_name2id(ref_model, mj.mjtObj.mjOBJ_BODY, body.name)
            for body in fly_with_adhesion.bodyseg_to_mjcfbody.values()
        ]

        name = fly_with_adhesion.name
        np.testing.assert_allclose(
            simulation.get_body_positions(name), ref_data.xpos[ref_ids], atol=1e-10
        )
        np.testing.assert_allclose(
            simulation.get_body_rotations(name), ref_data.xquat[ref_ids], atol=1e-10
        )


class TestSeparateTrochanterFemur:
    def test_kinematics_match_fused_model(self, neutral_pose):
        sims = []
        for make_fly, joint_preset in [
            (
                lambda: NeuroMechFly(name="fly", body_version="wangchen2023"),
                FusedTrochanterFemurJointPreset.LEGS_ONLY,
            ),
            (
                lambda: NeuroMechFlyWithSeparateTrochanterFemur(name="fly"),
                JointPreset.LEGS_ONLY,
            ),
        ]:
            fly = make_fly()
            skeleton = Skeleton(
                axis_order=AxisOrder.YAW_PITCH_ROLL, joint_preset=joint_preset
            )
            fly.add_joints(skeleton, neutral_pose=neutral_pose)
            world = TetheredWorld()
            world.add_fly(
                fly,
                spawn_position=[0, 0, 1.5],
                spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
            )
            sim = Simulation(world)
            sim.reset()
            segment_names = [seg.name for seg in fly.get_bodysegs_order()]
            positions = dict(zip(segment_names, sim.get_body_positions("fly")))
            sims.append((sim, positions))
        (fused_sim, fused_pos), (separate_sim, separate_pos) = sims

        # The femur has no DoF, so it is fused into the trochanter by `fusestatic`
        assert separate_sim.mj_model.nbody == fused_sim.mj_model.nbody
        assert len(separate_pos) == len(fused_pos) + 6
        for name, pos in fused_pos.items():
            name = name.replace("_trochanterfemur", "_trochanter")
            # 1 nm: the split rigging's positions are rounded (lm_tibia is 0.2 nm off)
            np.testing.assert_allclose(separate_pos[name], pos, atol=1e-6)


# ==============================================================================
# get_site_positions
# ==============================================================================


@pytest.fixture(scope="module")
def simulation_with_joint_sites(neutral_pose, skeleton_ypr):
    fly = NeuroMechFly(name="sites_sim_fly")
    fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
    fly.add_joint_sites(
        [
            AnatomicalJoint(BodySegment("c_thorax"), BodySegment("lf_coxa")),
            AnatomicalJoint(BodySegment("c_thorax"), BodySegment("rf_coxa")),
        ]
    )
    world = TetheredWorld(name="sites_sim_world")
    world.add_fly(
        fly,
        spawn_position=[0, 0, 1.5],
        spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
    )
    sim = Simulation(world)
    sim.reset()
    return sim, fly


class TestGetSitePositions:
    def test_returns_2d_array(self, simulation_with_joint_sites):
        sim, fly = simulation_with_joint_sites
        sim.reset()
        sim.step()
        positions = sim.get_site_positions(fly.name)
        assert positions.ndim == 2
        assert positions.shape[1] == 3

    def test_matches_added_site_count(self, simulation_with_joint_sites):
        sim, fly = simulation_with_joint_sites
        sim.reset()
        positions = sim.get_site_positions(fly.name)
        assert positions.shape[0] == len(fly.get_sites_order())

    def test_site_order_matches_add_order(self, simulation_with_joint_sites):
        _, fly = simulation_with_joint_sites
        expected = [
            AnatomicalJoint(BodySegment("c_thorax"), BodySegment("lf_coxa")),
            AnatomicalJoint(BodySegment("c_thorax"), BodySegment("rf_coxa")),
        ]
        assert fly.get_sites_order() == expected

    def test_matches_mujoco_site_xpos(self, simulation_with_joint_sites):
        sim, fly = simulation_with_joint_sites
        sim.reset()
        sim.step()
        expected = sim.mj_data.site_xpos[sim._internal_siteids_by_fly[fly.name], :]
        actual = sim.get_site_positions(fly.name)
        np.testing.assert_allclose(actual, expected, atol=1e-9)


# ==============================================================================
# set_actuator_inputs / get_actuator_forces
# ==============================================================================


class TestActuatorIO:
    def test_set_and_get_actuator_forces(
        self, simulation, fly_with_adhesion, skeleton_ypr
    ):
        simulation.reset()
        n_actuators = len(
            skeleton_ypr.get_actuated_dofs_from_preset(
                ActuatedDOFPreset.LEGS_ACTIVE_ONLY
            )
        )
        target_inputs = np.zeros(n_actuators)
        simulation.set_actuator_inputs(
            fly_with_adhesion.name, ActuatorType.POSITION, target_inputs
        )
        simulation.step()
        forces = simulation.get_actuator_forces(
            fly_with_adhesion.name, ActuatorType.POSITION
        )
        assert isinstance(forces, np.ndarray)
        assert len(forces) == n_actuators

    def test_set_actuator_inputs_wrong_length_raises(
        self, simulation, fly_with_adhesion, skeleton_ypr
    ):
        simulation.reset()
        n_actuators = len(
            skeleton_ypr.get_actuated_dofs_from_preset(
                ActuatedDOFPreset.LEGS_ACTIVE_ONLY
            )
        )
        bad_inputs = np.zeros(n_actuators + 5)
        with pytest.raises(ValueError):
            simulation.set_actuator_inputs(
                fly_with_adhesion.name, ActuatorType.POSITION, bad_inputs
            )


# ==============================================================================
# set_leg_adhesion_states
# ==============================================================================


class TestLegAdhesion:
    def test_set_all_adhesion_on(self, simulation, fly_with_adhesion):
        simulation.reset()
        adhesion_on = np.ones(6, dtype=bool)
        # Should not raise
        simulation.set_leg_adhesion_states(fly_with_adhesion.name, adhesion_on)
        simulation.step()

    def test_set_all_adhesion_off(self, simulation, fly_with_adhesion):
        simulation.reset()
        adhesion_off = np.zeros(6, dtype=bool)
        simulation.set_leg_adhesion_states(fly_with_adhesion.name, adhesion_off)
        simulation.step()

    def test_set_adhesion_wrong_length_raises(self, simulation, fly_with_adhesion):
        simulation.reset()
        with pytest.raises(ValueError):
            simulation.set_leg_adhesion_states(
                fly_with_adhesion.name, np.ones(5, dtype=bool)
            )


# ==============================================================================
# Ground contact info (requires FlatGroundWorld)
# ==============================================================================


class TestGroundContactInfo:
    @pytest.fixture(scope="class")
    @staticmethod
    def flat_sim(flat_world_with_fly, fly_with_joints):
        sim = Simulation(flat_world_with_fly)
        sim.reset()
        return sim

    def test_returns_six_tuples(self, flat_sim, fly_with_joints):
        flat_sim.reset()
        contact_found, forces, torques, positions, normals, tangents = (
            flat_sim.get_ground_contact_info(fly_with_joints.name)
        )
        assert len(contact_found) == 6
        assert np.all(contact_found >= 0)
        assert forces.shape == (6, 3)
        assert torques.shape == (6, 3)
        assert positions.shape == (6, 3)
        assert normals.shape == (6, 3)
        assert tangents.shape == (6, 3)

    def test_bodysegment_contact_forces_shape(self, flat_sim, fly_with_joints):
        flat_sim.reset()
        forces = flat_sim.get_bodysegment_contact_forces(
            fly_with_joints.name,
            [BodySegment("lf_tarsus5"), "rf_tarsus5"],
        )
        assert forces.shape == (2, 3)
        assert np.all(np.isfinite(forces))

    def test_bodysegment_contact_forces_sum_over_geoms(self):
        """Every geom of a multi-geom segment must count towards its force (#294)."""

        # Drop the fly tail first so that it lands on its abdomen, whose segments have
        # several geoms each.
        fly = FlyBody(name="flybody")
        world = FlatGroundWorld()
        tail_down = Rotation3D("quat", (np.cos(np.pi / 6), 0, -np.sin(np.pi / 6), 0))
        world.add_fly(fly, (0, 0, 2.0), tail_down)
        sim = Simulation(world)

        segments = [seg for seg, geoms in fly.bodyseg_to_mjcfgeom.items() if geoms[1:]]
        geom_ids = [
            [
                mj.mj_name2id(sim.mj_model, mj.mjtObj.mjOBJ_GEOM, geom.name)
                for geom in fly.bodyseg_to_mjcfgeom[seg]
            ]
            for seg in segments
        ]

        n_contacts_on_non_last_geom = 0
        for _ in range(1000):
            sim.step()
            expected = np.zeros((len(segments), 3))
            for contact_id, contact in enumerate(sim.mj_data.contact):
                for i, ids in enumerate(geom_ids):
                    if contact.geom2 in ids:
                        sign, geom_id = 1, contact.geom2
                    elif contact.geom1 in ids:
                        sign, geom_id = -1, contact.geom1
                    else:
                        continue
                    wrench = np.zeros(6)
                    mj.mj_contactForce(sim.mj_model, sim.mj_data, contact_id, wrench)
                    expected[i] += sign * contact.frame.reshape(3, 3).T @ wrench[:3]
                    n_contacts_on_non_last_geom += geom_id != ids[-1]
            forces = sim.get_bodysegment_contact_forces(fly.name, segments)
            np.testing.assert_allclose(forces, expected, atol=1e-9)

        assert n_contacts_on_non_last_geom > 0, "The test never exercised the case"


# ==============================================================================
# warmup
# ==============================================================================


class TestWarmup:
    def test_warmup_advances_time(self, simulation):
        simulation.reset()
        warmup_duration = 0.001  # 1 ms
        simulation.warmup(duration_s=warmup_duration)
        assert simulation.time > 0.0

    def test_warmup_zero_duration_does_not_change_time(self, simulation):
        simulation.reset()
        simulation.warmup(duration_s=0.0)
        assert simulation.time == pytest.approx(0.0)


# ==============================================================================
# step_with_profile / render_as_needed_with_profile / print_performance_report
# ==============================================================================


class TestProfilingMethods:
    def test_step_with_profile_advances_time(self, simulation):
        simulation.reset()
        dt = simulation.mj_model.opt.timestep
        simulation.step_with_profile()
        assert simulation.time == pytest.approx(dt, rel=1e-6)

    def test_step_with_profile_increments_step_counter(self, simulation):
        simulation.reset()
        assert simulation._curr_step == 0
        simulation.step_with_profile()
        assert simulation._curr_step == 1
        simulation.step_with_profile()
        assert simulation._curr_step == 2

    def test_step_with_profile_accumulates_physics_time(self, simulation):
        simulation.reset()
        assert simulation._total_physics_time_ns == 0
        simulation.step_with_profile()
        assert simulation._total_physics_time_ns > 0

    def test_reset_clears_profiling_counters(self, simulation):
        simulation.reset()
        for _ in range(5):
            simulation.step_with_profile()
        assert simulation._curr_step == 5
        assert simulation._total_physics_time_ns > 0
        simulation.reset()
        assert simulation._curr_step == 0
        assert simulation._total_physics_time_ns == 0
        assert simulation._total_render_time_ns == 0
        assert simulation._frames_rendered == 0

    def test_print_performance_report_outputs_table(self, simulation, capsys):
        simulation.reset()
        for _ in range(10):
            simulation.step_with_profile()
        simulation.print_performance_report()
        captured = capsys.readouterr()
        assert "PERFORMANCE" in captured.out
        assert "Physics" in captured.out


class TestSimulationCloseMethods:
    def test_close_no_renderers_is_noop(self, simulation):
        # Use a fresh Simulation so this mutation cannot leak into other tests that
        # share the module-scoped fixture instance.
        fresh_simulation = Simulation(simulation.world)
        # fresh simulation should have no renderers by default
        assert fresh_simulation.renderer is None
        assert fresh_simulation.eye_renderer is None
        # calling close should be a no-op and not raise
        fresh_simulation.close()

    def test_close_closes_both_renderers_and_is_idempotent(self, simulation):
        class _DummyRenderer:
            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

        dummy_a = _DummyRenderer()
        dummy_b = _DummyRenderer()
        # Use a fresh Simulation so this mutation cannot leak into other tests that
        # share the module-scoped fixture instance.
        fresh_simulation = Simulation(simulation.world)
        fresh_simulation.renderer = dummy_a
        fresh_simulation.eye_renderer = dummy_b

        fresh_simulation.close()
        assert dummy_a.closed is True
        assert dummy_b.closed is True

        # calling again should not raise and should leave state unchanged
        fresh_simulation.close()
        assert dummy_a.closed is True
        assert dummy_b.closed is True


# ==============================================================================
# set_renderer
# ==============================================================================


@pytest.mark.skipif(
    os.environ.get("SKIP_RENDERING_TESTS") == "1",
    reason="SKIP_RENDERING_TESTS=1 (eg. headless GL unavailable on this CI runner)",
)
class TestSetRenderer:
    def test_set_renderer_returns_renderer(self, simulation, fly_with_adhesion):
        from flygym.rendering import Renderer

        # Build a world with a camera for this test
        from flygym.compose.fly import NeuroMechFly, ActuatorType
        from flygym.compose.world import TetheredWorld
        from flygym.compose.pose import KinematicPosePreset
        from flygym.anatomy import (
            AxisOrder,
            JointPreset,
            Skeleton,
            ActuatedDOFPreset,
        )

        pose = KinematicPosePreset.NEUTRAL.get_pose_by_axis_order(
            AxisOrder.YAW_PITCH_ROLL
        )
        skeleton = Skeleton(
            axis_order=AxisOrder.YAW_PITCH_ROLL,
            joint_preset=JointPreset.LEGS_ONLY,
        )
        fly = NeuroMechFly(name="renderer_test_fly")
        fly.add_joints(skeleton, neutral_pose=pose)
        actuated_dofs = skeleton.get_actuated_dofs_from_preset(
            ActuatedDOFPreset.LEGS_ACTIVE_ONLY
        )
        fly.add_actuators(
            actuated_dofs, ActuatorType.POSITION, neutral_input=pose, kp=50
        )
        fly.add_leg_adhesion()
        fly.add_tracking_camera(name="trackcam")

        world = TetheredWorld(name="renderer_test_world")
        world.add_fly(
            fly,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
        )
        from flygym.simulation import Simulation

        sim = Simulation(world)
        cam_name = fly.cameraname_to_mjcfcamera["trackcam"].name

        renderer = sim.set_renderer(cam_name, camera_res=(64, 64))

        assert renderer is not None
        assert isinstance(renderer, Renderer)
        assert sim.renderer is renderer

    def test_render_as_needed_with_profile_tracks_frames(self, simulation):
        from flygym.compose.fly import NeuroMechFly, ActuatorType
        from flygym.compose.world import TetheredWorld
        from flygym.compose.pose import KinematicPosePreset
        from flygym.anatomy import (
            AxisOrder,
            JointPreset,
            Skeleton,
            ActuatedDOFPreset,
        )
        from flygym.simulation import Simulation

        pose = KinematicPosePreset.NEUTRAL.get_pose_by_axis_order(
            AxisOrder.YAW_PITCH_ROLL
        )
        skeleton = Skeleton(
            axis_order=AxisOrder.YAW_PITCH_ROLL,
            joint_preset=JointPreset.LEGS_ONLY,
        )
        fly = NeuroMechFly(name="profrender_fly")
        fly.add_joints(skeleton, neutral_pose=pose)
        actuated_dofs = skeleton.get_actuated_dofs_from_preset(
            ActuatedDOFPreset.LEGS_ACTIVE_ONLY
        )
        fly.add_actuators(
            actuated_dofs, ActuatorType.POSITION, neutral_input=pose, kp=50
        )
        fly.add_leg_adhesion()
        fly.add_tracking_camera(name="trackcam")

        world = TetheredWorld(name="profrender_world")
        world.add_fly(
            fly,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
        )
        sim = Simulation(world)
        cam_name = fly.cameraname_to_mjcfcamera["trackcam"].name

        sim.set_renderer(cam_name, camera_res=(64, 64))

        sim.reset()
        assert sim._frames_rendered == 0
        # First call at time=0 should render (time >= last_render + interval)
        rendered = sim.render_as_needed_with_profile()
        assert rendered is True
        assert sim._frames_rendered == 1
        assert sim._total_render_time_ns > 0
