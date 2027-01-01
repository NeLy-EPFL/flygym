"""Integration tests for flygym.compose (NeuroMechFly, World)."""

import warnings
import os

import pytest
import numpy as np
import mujoco as mj

from flygym.anatomy import (
    ALL_SEGMENT_NAMES,
    ALL_SEGMENT_NAMES_FUSED_TROCHANTERFEMUR,
    ActuatedDOFPreset,
    AxisOrder,
    FusedTrochanterFemurJointPreset,
    JointPreset,
    Skeleton,
    LEGS,
    AnatomicalJoint,
    BodySegment,
)
from flygym.flybody.anatomy_flybody import FlyBodyContactBodiesPreset
from flygym.compose.fly import (
    BaseFly,
    NeuroMechFly,
    FlyBody,
    Fly,
    ActuatorType,
    GeomFittingOption,
)
from flygym.compose.world import (
    BlocksTerrainWorld,
    FlatGroundWorld,
    GappedTerrainWorld,
    MixedTerrainWorld,
    TetheredWorld,
)
from flygym.compose.pose import KinematicPosePreset
from flygym.compose.physics import ContactParams
from flygym.utils.math import Rotation3D


# ==============================================================================
# Fly class hierarchy and deprecated aliases
# ==============================================================================


class TestFlyHierarchy:
    def test_concrete_models_subclass_basefly(self):
        assert issubclass(NeuroMechFly, BaseFly)
        assert issubclass(FlyBody, BaseFly)

    def test_flybody_does_not_subclass_neuromechfly(self):
        assert not issubclass(FlyBody, NeuroMechFly)

    def test_fly_is_deprecated_alias_for_neuromechfly(self):
        assert issubclass(Fly, NeuroMechFly)
        with pytest.warns(DeprecationWarning, match="NeuroMechFly"):
            fly = Fly()
        assert isinstance(fly, NeuroMechFly)
        assert fly.name == "nmf"

    def test_new_names_do_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            NeuroMechFly()
            FlyBody()


# ==============================================================================
# NeuroMechFly construction
# ==============================================================================


class TestFlyConstruction:
    def test_fly_default_name(self):
        fly = NeuroMechFly()
        assert fly.name == "nmf"

    def test_flybodyfly_default_name(self):
        fly = FlyBody()
        assert fly.name == "flybody"

    def test_flybody_air_is_in_mm_units(self):
        """Density in g/mm^3 and viscosity in g/(mm*s), like the rest of the model."""
        mj_model, _ = FlyBody(enable_fluid_forces=True).compile()
        assert mj_model.opt.density == pytest.approx(1.28e-6)
        assert mj_model.opt.viscosity == pytest.approx(1.85e-5)

    @pytest.mark.parametrize("enable_fluid_forces", [False, True])
    def test_flybody_fluid_forces_in_world(self, enable_fluid_forces):
        """The world applies the fly's MuJoCo settings again, which must not undo it."""
        fly = FlyBody(enable_fluid_forces=enable_fluid_forces)
        world = FlatGroundWorld()
        world.add_fly(fly, [0, 0, 0.7], Rotation3D("quat", [1, 0, 0, 0]))
        mj_model, _ = world.compile()
        assert (mj_model.opt.density > 0) == enable_fluid_forces
        assert (mj_model.opt.viscosity > 0) == enable_fluid_forces

    def test_fly_custom_name(self):
        fly = NeuroMechFly(name="myfly")
        assert fly.name == "myfly"

    def test_body_segments_populated(self):
        fly = NeuroMechFly()
        # All body segments should have a corresponding MJCF body and geom
        assert len(fly.bodyseg_to_mjcfbody) > 0
        assert len(fly.bodyseg_to_mjcfgeom) > 0
        assert set(fly.bodyseg_to_mjcfbody.keys()) == set(
            fly.bodyseg_to_mjcfgeom.keys()
        )

    def test_all_segment_names_present(self):
        fly = NeuroMechFly()
        body_names = {seg.name for seg in fly.bodyseg_to_mjcfbody}
        assert set(ALL_SEGMENT_NAMES) == body_names

    def test_no_joints_before_add_joints(self):
        fly = NeuroMechFly()
        assert fly.skeleton is None
        assert len(fly.jointdof_to_mjcfjoint) == 0

    def test_no_actuators_before_add_actuators(self):
        fly = NeuroMechFly()
        for ty in ActuatorType:
            assert len(fly.jointdof_to_mjcfactuator_by_type[ty]) == 0

    def test_compile_before_joints(self):
        """Should be able to compile a bare fly (no joints/actuators)."""
        fly = NeuroMechFly()
        mj_model, mj_data = fly.compile()
        assert mj_model is not None
        assert mj_data is not None


class TestFlyAddJoints:
    def test_skeleton_set_after_add_joints(self, fly_with_joints):
        assert fly_with_joints.skeleton is not None

    def test_joints_populated_for_legs_only(self, fly_with_joints):
        for dof in fly_with_joints.jointdof_to_mjcfjoint:
            assert dof.child.is_leg(), f"{dof.child.name} should be a leg segment"

    def test_number_of_joints(self, fly_with_joints, skeleton_ypr):
        expected = list(skeleton_ypr.iter_jointdofs())
        assert len(fly_with_joints.jointdof_to_mjcfjoint) == len(expected)

    def test_neutral_angles_stored(self, fly_with_joints):
        assert len(fly_with_joints.jointdof_to_neutralangle) > 0

    def test_add_joints_with_no_neutral_pose_defaults_to_zero(self, skeleton_ypr):
        fly = NeuroMechFly(name="noposefly")
        fly.add_joints(skeleton_ypr, neutral_pose=None)
        for angle in fly.jointdof_to_neutralangle.values():
            assert angle == 0.0

    def test_add_joints_invalid_neutral_pose_raises(self, skeleton_ypr):
        fly = NeuroMechFly(name="badposefly")
        with pytest.raises(ValueError, match="KinematicPose"):
            fly.add_joints(skeleton_ypr, neutral_pose={"not": "a_pose"})


class TestFlyAddActuators:
    def test_position_actuators_populated(self, fly_with_joints):
        pos_actuators = fly_with_joints.jointdof_to_mjcfactuator_by_type[
            ActuatorType.POSITION
        ]
        assert len(pos_actuators) > 0

    def test_actuator_count_matches_active_dofs(self, fly_with_joints, skeleton_ypr):
        active_dofs = skeleton_ypr.get_actuated_dofs_from_preset(
            ActuatedDOFPreset.LEGS_ACTIVE_ONLY
        )
        pos_actuators = fly_with_joints.jointdof_to_mjcfactuator_by_type[
            ActuatorType.POSITION
        ]
        assert len(pos_actuators) == len(active_dofs)

    def test_get_actuated_jointdofs_order_matches_add_actuators(
        self, fly_with_joints, skeleton_ypr
    ):
        active_dofs = skeleton_ypr.get_actuated_dofs_from_preset(
            ActuatedDOFPreset.LEGS_ACTIVE_ONLY
        )
        returned_order = list(
            fly_with_joints.get_actuated_jointdofs_order(ActuatorType.POSITION)
        )
        assert len(returned_order) == len(active_dofs)


class TestFlyAddLegAdhesion:
    def test_adhesion_actuators_added(self, fly_with_adhesion):
        assert len(fly_with_adhesion.leg_to_adhesionactuator) == 6

    def test_adhesion_for_each_leg(self, fly_with_adhesion):
        for leg in LEGS:
            assert leg in fly_with_adhesion.leg_to_adhesionactuator

    def test_add_leg_adhesion_twice_raises(self, fly_with_adhesion):
        with pytest.raises(ValueError, match="already been added"):
            fly_with_adhesion.add_leg_adhesion()

    def test_adhesion_control_range_is_normalized(self, fly_with_adhesion):
        for actuator in fly_with_adhesion.leg_to_adhesionactuator.values():
            assert list(actuator.ctrlrange) == pytest.approx([0.0, 1.0])


class TestFlyAddJointSites:
    def test_add_joint_sites_registers_sites(self):
        fly = NeuroMechFly(name="joint_sites_fly")
        joints = [
            AnatomicalJoint(BodySegment("c_thorax"), BodySegment("lf_coxa")),
            AnatomicalJoint(BodySegment("c_thorax"), BodySegment("rf_coxa")),
        ]
        returned = fly.add_joint_sites(joints)
        assert len(returned) == len(joints)
        assert len(fly.anatomicaljoint_to_mjcfsites) == len(joints)

    def test_add_joint_sites_duplicate_raises(self):
        fly = NeuroMechFly(name="joint_sites_dup_fly")
        joint = AnatomicalJoint(BodySegment("c_thorax"), BodySegment("lf_coxa"))
        fly.add_joint_sites([joint])
        with pytest.raises(ValueError, match="already been added"):
            fly.add_joint_sites([joint])

    def test_add_joint_sites_compiles(self):
        fly = NeuroMechFly(name="joint_sites_compile_fly")
        joints = [
            AnatomicalJoint(BodySegment("c_thorax"), BodySegment("lf_coxa")),
            AnatomicalJoint(BodySegment("c_thorax"), BodySegment("rf_coxa")),
        ]
        fly.add_joint_sites(joints)
        mj_model, _ = fly.compile()
        assert mj_model.nsite >= len(joints)

    def test_get_sites_order_matches_add_order(self):
        fly = NeuroMechFly(name="joint_sites_order_fly")
        joints = [
            AnatomicalJoint(BodySegment("c_thorax"), BodySegment("lf_coxa")),
            AnatomicalJoint(BodySegment("c_thorax"), BodySegment("rf_coxa")),
        ]
        fly.add_joint_sites(joints)
        assert fly.get_sites_order() == joints


class TestFlyCompile:
    def test_compile_produces_mujoco_model(self, fly_with_joints):
        mj_model, mj_data = fly_with_joints.compile()
        assert isinstance(mj_model, mj.MjModel)
        assert isinstance(mj_data, mj.MjData)

    def test_compiled_model_has_correct_n_joints(self, fly_with_joints, skeleton_ypr):
        mj_model, _ = fly_with_joints.compile()
        expected_dofs = len(list(skeleton_ypr.iter_jointdofs()))
        # Each hinge joint contributes 1 DoF; the freejoints are absent (no world yet)
        # nv should equal n_leg_dofs (no freejoint here, standalone fly)
        assert mj_model.nv == expected_dofs

    def test_get_bodysegs_order_length(self, fly_with_joints):
        order = list(fly_with_joints.get_bodysegs_order())
        assert len(order) == len(ALL_SEGMENT_NAMES)

    def test_get_jointdofs_order_length(self, fly_with_joints, skeleton_ypr):
        expected = list(skeleton_ypr.iter_jointdofs())
        order = list(fly_with_joints.get_jointdofs_order())
        assert len(order) == len(expected)

    def test_get_legs_order(self, fly_with_joints):
        assert fly_with_joints.get_legs_order() == LEGS


# ==============================================================================
# FlatGroundWorld
# ==============================================================================


class TestFlatGroundWorld:
    def test_construction(self):
        world = FlatGroundWorld()
        assert world is not None
        assert len(world.fly_lookup) == 0

    def test_custom_name(self):
        world = FlatGroundWorld(name="myworld")
        assert world.mjcf_root.modelname == "myworld"

    def test_add_fly_registers_in_lookup(self, flat_world_with_fly, fly_with_joints):
        assert fly_with_joints.name in flat_world_with_fly.fly_lookup

    def test_duplicate_fly_name_raises(self):
        # Use fresh NeuroMechFly instances and TetheredWorld (no ground-contact sensors)
        # so bare flies compile cleanly. The name-uniqueness check is world-agnostic.
        fly_a = NeuroMechFly(name="dupfly")
        fly_b = NeuroMechFly(name="dupfly")
        world = TetheredWorld(name="dupworld")
        world.add_fly(
            fly_a,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
        )
        with pytest.raises(ValueError, match="already exists"):
            world.add_fly(
                fly_b,
                spawn_position=[1, 0, 1.5],
                spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
            )

    def test_spawn_rotation_must_be_quat(self):
        # Use a fresh, unattached fly so dm_control doesn't error first
        fly = NeuroMechFly(name="quatfly")
        world = TetheredWorld(name="rotworld")
        with pytest.raises(ValueError, match="quaternion"):
            world.add_fly(
                fly,
                spawn_position=[0, 0, 1.5],
                spawn_rotation=Rotation3D("euler", [0, 0, 0]),
            )

    def test_compile_returns_mujoco_model(self, flat_world_with_fly):
        mj_model, mj_data = flat_world_with_fly.compile()
        assert isinstance(mj_model, mj.MjModel)
        assert isinstance(mj_data, mj.MjData)

    def test_compiled_model_has_freejoint(self, flat_world_with_fly):
        """NeuroMechFly should be attached with a 6-DoF free joint (7 qpos, 6 qvel)."""
        mj_model, _ = flat_world_with_fly.compile()
        # Free joint: 7 qpos (xyz + quat) + n_leg_dofs
        assert mj_model.nq > 7
        assert mj_model.nv > 6

    def test_contact_sensors_populated(self, flat_world_with_fly):
        assert flat_world_with_fly.legpos_to_groundcontactsensors_by_fly is not None
        fly_name = list(flat_world_with_fly.fly_lookup.keys())[0]
        sensors = flat_world_with_fly.legpos_to_groundcontactsensors_by_fly[fly_name]
        assert len(sensors) == 6  # one per leg

    def test_contact_sensors_with_multiple_flies(self):
        world = FlatGroundWorld()
        for i, fly_name in enumerate(["fly0", "fly1"]):
            world.add_fly(
                NeuroMechFly(name=fly_name),
                spawn_position=[3 * i, 0, 1.5],
                spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
            )
        mj_model, _ = world.compile()
        for fly_name in ["fly0", "fly1"]:
            sensors = world.legpos_to_groundcontactsensors_by_fly[fly_name]
            assert len(sensors) == 6
            for sensor in sensors.values():
                assert mj_model.sensor(sensor.name).id >= 0

    def test_world_dof_neutral_states_set(self, flat_world_with_fly):
        # world_dof_neutral_states is a set of the world-level DoF (joint) names;
        # a free-jointed fly contributes its free joint, named after the fly.
        dof_names = flat_world_with_fly.world_dof_neutral_states
        assert isinstance(dof_names, set)
        fly_name = list(flat_world_with_fly.fly_lookup.keys())[0]
        assert fly_name in dof_names

    def test_accepts_flybody_contact_preset(self):
        fly = FlyBody(name="flybody_contact_test")
        world = FlatGroundWorld(name="flybody_contact_world")
        world.add_fly(
            fly,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
            bodysegs_with_ground_contact=FlyBodyContactBodiesPreset.LEGS_ONLY,
            add_ground_contact_sensors=False,
        )
        assert fly.name in world.fly_lookup


class TestMixedTerrainWorld:
    @pytest.mark.parametrize(
        "world_cls",
        [GappedTerrainWorld, BlocksTerrainWorld, MixedTerrainWorld],
    )
    def test_complex_terrain_construction(self, world_cls):
        world = world_cls()
        assert len(world.ground_geoms) > 1

    def test_mixed_terrain_does_not_create_flat_ground_plane_attr(self):
        world = MixedTerrainWorld()
        assert not hasattr(world, "ground_geom")

    def test_block_section_uses_v1_height_profile(self):
        world = MixedTerrainWorld()
        block_tops = [
            float(geom.pos[2] + geom.size[2])
            for geom in world.ground_geoms
            if geom.name.startswith("ground_mixed_block")
        ]
        base_heights = [
            float(geom.pos[2])
            for geom in world.ground_geoms
            if geom.name.startswith("ground_base")
        ]

        assert min(block_tops) == pytest.approx(-0.35)
        assert max(block_tops) == pytest.approx(0.0)
        assert base_heights == pytest.approx([-1.0, -1.0, -1.0])

    def test_custom_ranges_are_used(self):
        world = MixedTerrainWorld(x_ranges=((0, 9),), y_range=(-2, 2))
        base_geoms = [
            geom for geom in world.ground_geoms if geom.name.startswith("ground_base")
        ]
        assert len(base_geoms) == 1
        assert float(base_geoms[0].pos[0]) == pytest.approx(4.5)
        assert float(base_geoms[0].size[1]) == pytest.approx(2.0)


class TestTetheredWorld:
    def test_construction(self):
        world = TetheredWorld()
        assert world is not None

    def test_add_fly_registers_in_lookup(self, tethered_world_with_fly):
        assert "tethered_fly" in tethered_world_with_fly.fly_lookup

    def test_compile_returns_mujoco_model(self, tethered_world_with_fly):
        mj_model, mj_data = tethered_world_with_fly.compile()
        assert isinstance(mj_model, mj.MjModel)
        assert isinstance(mj_data, mj.MjData)


# ==============================================================================
# NeuroMechFly.add_tracking_camera
# ==============================================================================


class TestFlyAddTrackingCamera:
    def test_camera_registered_in_lookup(self):
        fly = NeuroMechFly(name="cam_fly")
        fly.add_tracking_camera(name="trackcam")
        assert "trackcam" in fly.cameraname_to_mjcfcamera

    def test_returns_mjcf_element(self):
        fly = NeuroMechFly(name="cam_fly2")
        cam = fly.add_tracking_camera()
        assert cam is not None

    def test_custom_name(self):
        fly = NeuroMechFly(name="cam_fly3")
        fly.add_tracking_camera(name="sidecam")
        assert "sidecam" in fly.cameraname_to_mjcfcamera
        assert "trackcam" not in fly.cameraname_to_mjcfcamera

    def test_multiple_cameras(self):
        fly = NeuroMechFly(name="cam_fly4")
        fly.add_tracking_camera(name="front")
        fly.add_tracking_camera(name="back")
        assert "front" in fly.cameraname_to_mjcfcamera
        assert "back" in fly.cameraname_to_mjcfcamera

    def test_camera_compiles_in_model(self, skeleton_ypr, neutral_pose):
        fly = NeuroMechFly(name="cam_fly5")
        fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
        fly.add_tracking_camera(name="trackcam")
        world = TetheredWorld(name="cam_world")
        world.add_fly(
            fly,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
        )
        mj_model, _ = world.compile()
        assert mj_model.ncam == 1

    def test_camera_name_after_world_attachment(self, skeleton_ypr, neutral_pose):
        """After attaching to a world, the camera's .name includes the fly's prefix."""
        fly = NeuroMechFly(name="cam_fly6")
        fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
        fly.add_tracking_camera(name="trackcam")
        world = TetheredWorld(name="cam_world2")
        world.add_fly(
            fly,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
        )
        mj_model, _ = world.compile()
        cam_element = fly.cameraname_to_mjcfcamera["trackcam"]
        cam_id = mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_CAMERA, cam_element.name)
        assert cam_id >= 0, "Camera should be findable in the compiled model"

    def test_camera_parented_to_root_body(self, skeleton_ypr, neutral_pose):
        """The tracking camera must be a child of the fly's root body so that
        ``track`` mode follows the fly. A camera in the world body would not move
        (the world never moves), which is the bug this guards against. A freely
        spawned fly keeps its root body dynamic (not fused into the world), so the
        camera stays parented to it."""
        fly = NeuroMechFly(name="cam_fly7")
        fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
        fly.add_tracking_camera(name="trackcam")
        world = FlatGroundWorld(name="cam_world3")
        world.add_fly(
            fly,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
        )
        mj_model, _ = world.compile()
        cam_element = fly.cameraname_to_mjcfcamera["trackcam"]
        cam_id = mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_CAMERA, cam_element.name)
        parent_body = mj.mj_id2name(
            mj_model, mj.mjtObj.mjOBJ_BODY, mj_model.cam_bodyid[cam_id]
        )
        root_body_id = mj.mj_name2id(
            mj_model, mj.mjtObj.mjOBJ_BODY, f"{fly.name}/{fly.root_segment.name}"
        )
        assert mj_model.cam_bodyid[cam_id] == root_body_id, (
            f"Tracking camera parent is '{parent_body}', expected the root body "
            f"'{fly.name}/{fly.root_segment.name}'."
        )

    @pytest.mark.skipif(
        os.environ.get("SKIP_RENDERING_TESTS") == "1",
        reason="SKIP_RENDERING_TESTS=1 (eg. headless GL unavailable on this CI runner)",
    )
    def test_camera_follows_moving_body(self, skeleton_ypr, neutral_pose):
        """End-to-end check that ``track`` mode keeps the camera at a constant offset
        from the fly as the fly translates."""
        fly = NeuroMechFly(name="cam_fly8")
        fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
        fly.add_tracking_camera(name="trackcam")
        world = FlatGroundWorld(name="cam_world4")
        world.add_fly(
            fly,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
        )
        mj_model, mj_data = world.compile()
        cam_element = fly.cameraname_to_mjcfcamera["trackcam"]
        cam_id = mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_CAMERA, cam_element.name)
        root_body_id = mj.mj_name2id(
            mj_model, mj.mjtObj.mjOBJ_BODY, f"{fly.name}/{fly.root_segment.name}"
        )

        renderer = mj.Renderer(mj_model, 64, 64)
        mj.mj_forward(mj_model, mj_data)
        renderer.update_scene(mj_data, cam_id)
        cam_pos_before = np.array(renderer.scene.camera[0].pos)
        body_pos_before = mj_data.xpos[root_body_id].copy()

        # Translate the fly via its free joint (qpos layout: x, y, z, qw, qx, qy, qz).
        free_adr = mj_model.jnt_qposadr[
            mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_JOINT, fly.name)
        ]
        mj_data.qpos[free_adr + 1] += 5.0  # move +5 mm in y
        mj.mj_forward(mj_model, mj_data)
        renderer.update_scene(mj_data, cam_id)
        cam_pos_after = np.array(renderer.scene.camera[0].pos)
        body_pos_after = mj_data.xpos[root_body_id]
        renderer.close()

        body_shift = body_pos_after - body_pos_before
        cam_shift = cam_pos_after - cam_pos_before
        np.testing.assert_allclose(cam_shift, body_shift, atol=1e-3)

    @pytest.mark.skipif(
        os.environ.get("SKIP_RENDERING_TESTS") == "1",
        reason="SKIP_RENDERING_TESTS=1 (eg. headless GL unavailable on this CI runner)",
    )
    def test_pos_offset_is_relative_to_root_segment(self, skeleton_ypr, neutral_pose):
        """``pos_offset`` is expressed in the root segment's body frame: the camera
        sits at ``root_body_pos + pos_offset``. With an upright spawn the root frame is
        world-aligned, so the world-space camera-to-root offset equals ``pos_offset``.
        """
        fly = NeuroMechFly(name="cam_off_fly")
        fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
        offset = (1.0, 2.0, 3.0)
        fly.add_tracking_camera(name="trackcam", pos_offset=offset)
        world = FlatGroundWorld(name="cam_off_world")
        world.add_fly(
            fly,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
        )
        mj_model, mj_data = world.compile()
        mj.mj_forward(mj_model, mj_data)
        cam_id = mj.mj_name2id(
            mj_model,
            mj.mjtObj.mjOBJ_CAMERA,
            fly.cameraname_to_mjcfcamera["trackcam"].name,
        )
        root_id = mj.mj_name2id(
            mj_model, mj.mjtObj.mjOBJ_BODY, f"{fly.name}/{fly.root_segment.name}"
        )
        np.testing.assert_allclose(
            mj_data.cam_xpos[cam_id] - mj_data.xpos[root_id], offset, atol=1e-4
        )

    def test_pos_offset_invariant_across_compile_contexts(
        self, skeleton_ypr, neutral_pose
    ):
        """The same ``pos_offset`` places the camera identically relative to the fly
        whether the root is free-jointed (``FlatGroundWorld``), rigidly held
        (``TetheredWorld``), or the fly is compiled on its own. This guards the
        fusestatic/tracking-camera handling that keeps the offset frame consistent."""
        offset = (1.0, 2.0, 3.0)

        def cam_offset_relative_to_root(mj_model, mj_data, cam_name, root_name):
            mj.mj_forward(mj_model, mj_data)
            cam_id = mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_CAMERA, cam_name)
            root_id = mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_BODY, root_name)
            assert cam_id >= 0 and root_id >= 0
            return mj_data.cam_xpos[cam_id] - mj_data.xpos[root_id]

        # Standalone fly (no world, no free joint).
        fly = NeuroMechFly(name="inv_fly_standalone")
        fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
        fly.add_tracking_camera(name="trackcam", pos_offset=offset)
        mj_model, mj_data = fly.compile()
        offsets = [
            cam_offset_relative_to_root(
                mj_model,
                mj_data,
                fly.cameraname_to_mjcfcamera["trackcam"].name,
                fly.root_segment.name,
            )
        ]

        # Attached to each world type.
        for i, world_cls in enumerate((FlatGroundWorld, TetheredWorld)):
            fly = NeuroMechFly(name=f"inv_fly_{i}")
            fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
            fly.add_tracking_camera(name="trackcam", pos_offset=offset)
            world = world_cls(name=f"inv_world_{i}")
            world.add_fly(
                fly,
                spawn_position=[0, 0, 1.5],
                spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
            )
            mj_model, mj_data = world.compile()
            offsets.append(
                cam_offset_relative_to_root(
                    mj_model,
                    mj_data,
                    fly.cameraname_to_mjcfcamera["trackcam"].name,
                    f"{fly.name}/{fly.root_segment.name}",
                )
            )

        for other in offsets[1:]:
            np.testing.assert_allclose(other, offsets[0], atol=1e-4)
        np.testing.assert_allclose(offsets[0], offset, atol=1e-4)

    def test_standalone_fly_compile_keeps_root_segment(
        self, skeleton_ypr, neutral_pose
    ):
        """A fly compiled on its own (e.g. for ``preview_model``) keeps its root
        segment instead of fusing it into the worldbody, so the tracking camera is
        parented to the root rather than silently falling back to the world body."""
        fly = NeuroMechFly(name="standalone_cam_fly")
        fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
        fly.add_tracking_camera(name="trackcam")
        mj_model, _ = fly.compile()
        root_id = mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_BODY, fly.root_segment.name)
        assert root_id >= 0, "Root segment must survive standalone compilation"
        cam_id = mj.mj_name2id(
            mj_model,
            mj.mjtObj.mjOBJ_CAMERA,
            fly.cameraname_to_mjcfcamera["trackcam"].name,
        )
        assert mj_model.cam_bodyid[cam_id] == root_id, (
            "Standalone tracking camera must be parented to the root segment, "
            "not the world body."
        )

    def test_tethered_world_keeps_root_segment_as_mocap(
        self, skeleton_ypr, neutral_pose
    ):
        """In a ``TetheredWorld`` the root has no free joint and would be fused into
        the worldbody. It is kept as a mocap body so the tracking camera still follows
        it instead of tracking the (stationary) worldbody."""
        fly = NeuroMechFly(name="teth_keep_fly")
        fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
        fly.add_tracking_camera(name="trackcam")
        world = TetheredWorld(name="teth_keep_world")
        world.add_fly(
            fly,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
        )
        mj_model, _ = world.compile()
        root_id = mj.mj_name2id(
            mj_model, mj.mjtObj.mjOBJ_BODY, f"{fly.name}/{fly.root_segment.name}"
        )
        assert root_id >= 0, "Root segment must survive (not be fused) in TetheredWorld"
        assert mj_model.body_mocapid[root_id] >= 0, (
            "Root segment should be a mocap body"
        )
        cam_id = mj.mj_name2id(
            mj_model,
            mj.mjtObj.mjOBJ_CAMERA,
            fly.cameraname_to_mjcfcamera["trackcam"].name,
        )
        assert mj_model.cam_bodyid[cam_id] == root_id

    def test_tethered_world_still_fuses_other_static_bodies(
        self, skeleton_ypr, neutral_pose
    ):
        """Only the root segment is exempted from fusing. Other jointless segments
        (e.g. the head in a legs-only model) are still fused, preserving the
        ``fusestatic`` performance optimization rather than disabling it wholesale."""
        fly = NeuroMechFly(name="teth_fuse_fly")
        fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
        fly.add_tracking_camera(name="trackcam")
        world = TetheredWorld(name="teth_fuse_world")
        world.add_fly(
            fly,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
        )
        mj_model, _ = world.compile()
        head_id = mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_BODY, f"{fly.name}/c_head")
        assert head_id == -1, (
            "A jointless non-root segment (head) should be fused away, confirming "
            "fusestatic is still active for everything but the root segment."
        )


# ==============================================================================
# NeuroMechFly.colorize
# ==============================================================================


class TestFlyColorize:
    def test_colorize_succeeds(self):
        fly = NeuroMechFly(name="color_fly")
        fly.colorize()  # should not raise

    def test_colorize_adds_materials(self):
        fly = NeuroMechFly(name="color_fly2")
        fly.colorize()
        # After colorize, there should be materials in the MJCF asset section
        materials = fly.mjcf_root.materials
        assert len(materials) > 0

    def test_colorize_compiles(self):
        fly = NeuroMechFly(name="color_fly3")
        fly.colorize()
        mj_model, _ = fly.compile()
        assert mj_model is not None


# ==============================================================================
# save_xml_with_assets
# ==============================================================================


class TestSaveXmlWithAssets:
    def test_exports_xml_and_assets(self, tmp_path):
        fly = NeuroMechFly(name="export_fly")
        fly.save_xml_with_assets(tmp_path)
        assert list(tmp_path.glob("*.xml")), "expected an exported XML file"
        assert list(tmp_path.glob("*.stl")), "expected exported mesh assets"

    def test_exported_xml_is_self_contained(self, tmp_path, skeleton_ypr, neutral_pose):

        fly = NeuroMechFly(name="export_fly2")
        fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
        fly.save_xml_with_assets(tmp_path)
        xml_path = next(tmp_path.glob("*.xml"))
        # Loadable on its own with assets resolved relative to the XML directory.
        model = mj.MjModel.from_xml_path(str(xml_path))
        assert model.nbody > 1

    def test_save_does_not_break_later_compile(
        self, tmp_path, skeleton_ypr, neutral_pose
    ):
        # save_xml_with_assets must not mutate the live spec (it previously
        # relativized mesh paths in place, breaking subsequent compile()).
        fly = NeuroMechFly(name="export_fly3")
        fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
        fly.save_xml_with_assets(tmp_path)
        mj_model, _ = fly.compile()
        assert mj_model.nbody > 1


# ==============================================================================
# NeuroMechFly.add_leg_adhesion with per-leg dict gain
# ==============================================================================


class TestFlyAddLegAdhesionDictGain:
    def test_per_leg_gain_applied(self):
        fly = NeuroMechFly(name="dict_gain_fly")
        gains = {leg: float(i + 1) for i, leg in enumerate(LEGS)}
        fly.add_leg_adhesion(gain=gains)
        assert len(fly.leg_to_adhesionactuator) == 6
        for leg in LEGS:
            assert leg in fly.leg_to_adhesionactuator

    def test_per_leg_gain_compiles(self):
        fly = NeuroMechFly(name="dict_gain_fly2")
        gains = {leg: 2.0 for leg in LEGS}
        fly.add_leg_adhesion(gain=gains)
        mj_model, _ = fly.compile()
        assert mj_model.nu == 6  # 6 adhesion actuators


# ==============================================================================
# NeuroMechFly.add_joints with KinematicPosePreset
# ==============================================================================


class TestFlyAddJointsWithPreset:
    def test_add_joints_with_preset_neutral_pose(self, skeleton_ypr):
        fly = NeuroMechFly(name="preset_pose_fly")
        fly.add_joints(skeleton_ypr, neutral_pose=KinematicPosePreset.NEUTRAL)
        assert fly.skeleton is not None
        assert len(fly.jointdof_to_neutralangle) > 0

    def test_preset_neutral_angles_nonzero(self, skeleton_ypr):
        """Neutral angles loaded from preset should not all be zero."""
        fly = NeuroMechFly(name="preset_pose_fly2")
        fly.add_joints(skeleton_ypr, neutral_pose=KinematicPosePreset.NEUTRAL)
        angles = list(fly.jointdof_to_neutralangle.values())
        assert any(a != 0.0 for a in angles)


# ==============================================================================
# NeuroMechFly.add_actuators with KinematicPosePreset as neutral_input
# ==============================================================================


class TestFlyAddActuatorsWithPreset:
    def test_neutral_input_from_preset(self, skeleton_ypr):
        fly = NeuroMechFly(name="preset_act_fly")
        fly.add_joints(skeleton_ypr, neutral_pose=KinematicPosePreset.NEUTRAL)
        actuated_dofs = skeleton_ypr.get_actuated_dofs_from_preset(
            ActuatedDOFPreset.LEGS_ACTIVE_ONLY
        )
        fly.add_actuators(
            actuated_dofs,
            ActuatorType.POSITION,
            neutral_input=KinematicPosePreset.NEUTRAL,
            kp=50,
        )
        # Neutral actions should be non-trivial (from the actual neutral pose)
        actions = list(
            fly.jointdof_to_neutralaction_by_type[ActuatorType.POSITION].values()
        )
        assert any(a != 0.0 for a in actions)


# ==============================================================================
# FlatGroundWorld: custom contact params and body presets
# ==============================================================================


class TestFlatGroundWorldContactOptions:
    def test_add_fly_with_custom_contact_params(self, skeleton_ypr, neutral_pose):
        fly = NeuroMechFly(name="custom_contact_fly")
        fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
        world = FlatGroundWorld(name="custom_contact_world")
        custom_params = ContactParams(sliding_friction=2.0)
        world.add_fly(
            fly,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
            ground_contact_params=custom_params,
        )
        mj_model, _ = world.compile()
        assert mj_model is not None

    def test_add_fly_legs_only_contact_preset(self, skeleton_ypr, neutral_pose):
        fly = NeuroMechFly(name="legs_only_fly")
        fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
        world = FlatGroundWorld(name="legs_only_world")
        world.add_fly(
            fly,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
            bodysegs_with_ground_contact=fly.CONTACT_BODIES_PRESET_CLASS.LEGS_ONLY,
        )
        mj_model, _ = world.compile()
        assert mj_model is not None

    def test_add_fly_without_ground_contact_sensors(self, skeleton_ypr, neutral_pose):
        fly = NeuroMechFly(name="nosensor_fly")
        fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
        world = FlatGroundWorld(name="nosensor_world")
        world.add_fly(
            fly,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
            add_ground_contact_sensors=False,
        )
        assert world.legpos_to_groundcontactsensors_by_fly is None

    def test_add_fly_tibia_tarsus_contact_preset(self, skeleton_ypr, neutral_pose):
        fly = NeuroMechFly(name="tt_fly")
        fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
        world = FlatGroundWorld(name="tt_world")
        world.add_fly(
            fly,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
            bodysegs_with_ground_contact=fly.CONTACT_BODIES_PRESET_CLASS.TIBIA_TARSUS_ONLY,
        )
        mj_model, _ = world.compile()
        assert mj_model is not None


# ==============================================================================
# NeuroMechFly body versions
# ==============================================================================


class TestBodyVersions:
    def test_invalid_body_version_raises(self):
        with pytest.raises(ValueError, match="body_version"):
            NeuroMechFly(body_version="nmf2024")

    @pytest.mark.parametrize(
        "body_version, segment_names",
        [
            ("rev2026", ALL_SEGMENT_NAMES),
            ("wangchen2023", ALL_SEGMENT_NAMES_FUSED_TROCHANTERFEMUR),
        ],
    )
    def test_body_segments(self, body_version, segment_names):
        fly = NeuroMechFly(body_version=body_version)
        assert {seg.name for seg in fly.bodyseg_to_mjcfbody} == set(segment_names)
        # The anatomy settings match the body segments
        contact_preset = fly.CONTACT_BODIES_PRESET_CLASS.ALL
        assert {seg.name for seg in contact_preset.to_body_segments_list()} == set(
            segment_names
        )
        assert {f"lf_{link}" for link in fly.LEG_LINKS} <= set(segment_names)

    def test_rev2026_claws_and_pulvilli_are_visual_only(self):
        fly = NeuroMechFly(body_version="rev2026")
        fly.colorize()
        mj_model, _ = fly.compile()
        # Same model without the visual-only geoms
        spec_without = fly.mjcf_root.copy()
        for geoms in fly.bodyseg_to_mjcfvisualgeom.values():
            for geom in geoms:
                spec_without.delete(spec_without.geom(geom.name))
        spec_without.compiler.fusestatic = False  # as in `fly.compile()`
        model_without = spec_without.compile()
        np.testing.assert_array_equal(mj_model.body_mass, model_without.body_mass)
        np.testing.assert_array_equal(mj_model.body_inertia, model_without.body_inertia)
        for leg in LEGS:
            tarsus5 = BodySegment(f"{leg}_tarsus5")
            visual_geoms = fly.bodyseg_to_mjcfvisualgeom[tarsus5]
            assert [g.name for g in visual_geoms] == [f"{leg}_claws", f"{leg}_pulvilli"]
            for geom in visual_geoms:
                geom_id = mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_GEOM, geom.name)
                assert mj_model.geom_contype[geom_id] == 0
                assert mj_model.geom_conaffinity[geom_id] == 0
                assert mj_model.geom_group[geom_id] == 0
                assert mj_model.body(mj_model.geom_bodyid[geom_id]).name == tarsus5.name
            assert len(fly.bodyseg_to_mjcfgeom[tarsus5]) == 1

    def test_rev2026_claws_have_no_ground_contact(self):
        fly = NeuroMechFly(name="contact_fly", body_version="rev2026")
        world = FlatGroundWorld()
        world.add_fly(
            fly,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
            bodysegs_with_ground_contact=fly.CONTACT_BODIES_PRESET_CLASS.ALL,
        )
        pair_names = [pair.name for pair in world.mjcf_root.pairs]
        assert any("tarsus5" in name for name in pair_names)
        assert not any("claws" in name or "pulvilli" in name for name in pair_names)

    def test_wangchen2023_has_no_visual_only_geoms(self):
        fly = NeuroMechFly(body_version="wangchen2023")
        assert fly.bodyseg_to_mjcfvisualgeom == {}

    @pytest.mark.parametrize(
        "preset",
        [
            KinematicPosePreset.NEUTRAL,
            KinematicPosePreset.NEUTRAL_FREE,
            KinematicPosePreset.NEUTRAL_TETHERED,
        ],
    )
    def test_pose_presets_on_rev2026(self, preset):
        fly = NeuroMechFly(body_version="rev2026")
        skeleton = Skeleton(
            axis_order=AxisOrder.YAW_PITCH_ROLL,
            joint_preset=JointPreset.ALL_BIOLOGICAL,
        )
        fly.add_joints(skeleton, neutral_pose=preset)
        lookup = fly.get_pose_lookup(preset)
        # Every DoF with an angle in the preset exists on the fly
        assert set(lookup) <= {dof.name for dof in skeleton.iter_jointdofs()}
        assert any(angle != 0 for angle in fly.jointdof_to_neutralangle.values())

    def test_rev2026_pose_preset_on_wangchen2023_raises(self):
        fly = NeuroMechFly(body_version="wangchen2023")
        skeleton = Skeleton(
            axis_order=AxisOrder.YAW_PITCH_ROLL,
            joint_preset=FusedTrochanterFemurJointPreset.LEGS_ONLY,
        )
        with pytest.raises(ValueError, match="rev2026"):
            fly.add_joints(skeleton, neutral_pose=KinematicPosePreset.NEUTRAL_FREE)


# ==============================================================================
# NeuroMechFly construction options
# ==============================================================================


class TestFlyConstructionOptions:
    def test_fullsize_mesh_type(self):
        from flygym.compose.fly import MeshType

        fly = NeuroMechFly(name="fullsize_fly", mesh_type=MeshType.FULLSIZE)
        assert fly is not None
        mj_model, _ = fly.compile()
        assert mj_model is not None

    def test_claws_to_capsules_fitting(self):
        fly = NeuroMechFly(
            name="capsule_fly", geom_fitting_option=GeomFittingOption.CLAWS_TO_CAPSULES
        )
        assert fly is not None
        mj_model, _ = fly.compile()
        assert mj_model is not None

    def test_all_to_capsules_fitting(self):
        fly = NeuroMechFly(
            name="all_capsule_fly",
            geom_fitting_option=GeomFittingOption.ALL_TO_CAPSULES,
        )
        assert fly is not None
        mj_model, _ = fly.compile()
        assert mj_model is not None
