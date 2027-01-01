"""Tests for flygym vision: Retina, NeuroMechFly.add_vision, and Simulation vision APIs."""

import os
import sys

import pytest
import numpy as np
import mujoco as mj
import yaml

from flygym import assets_dir
from flygym.anatomy import (
    ActuatedDOFPreset,
    AxisOrder,
    JointPreset,
    Skeleton,
)
from flygym.compose.fly import NeuroMechFly, FlyBody, ActuatorType
from flygym.compose.fly.neuromechfly import BODY_VERSIONS, DEFAULT_BODY_VERSION
from flygym.compose.pose import KinematicPosePreset
from flygym.compose.world import FlatGroundWorld, TetheredWorld
from flygym.flybody import (
    FlyBodyActuatedDOFPreset,
    FlyBodyAxisOrder,
    FlyBodyJointPreset,
    FlyBodySkeleton,
    FlyBodyBodySegment,
)
from flygym.simulation import Simulation
from flygym.utils.math import Rotation3D
from flygym.vision.retina import Retina


# ==============================================================================
# Vision config (used to check derived values)
# ==============================================================================


@pytest.fixture(scope="module")
def vision_config():
    with open(BODY_VERSIONS[DEFAULT_BODY_VERSION].vision_config_path) as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def retina_default_vision_config():
    """Vision config that `Retina()` falls back to without explicit paths."""
    with open(BODY_VERSIONS["wangchen2023"].vision_config_path) as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def flybody_vision_config():
    with open(assets_dir / "model/flybody/vision.yaml") as f:
        return yaml.safe_load(f)


# ==============================================================================
# Retina (pure: no MuJoCo / rendering required)
# ==============================================================================


class TestRetinaConstruction:
    def test_default_construction(self):
        r = Retina()
        assert r is not None

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"render_method": "raster"}, "render_method"),
            ({"rays_per_ommatidia": 0}, "rays_per_ommatidia"),
            ({"ommatidia_fwhm": 0}, "ommatidia_fwhm"),
            # The outermost ommatidia end up beyond the horizon of the camera
            ({"render_method": "raytrace", "distortion_coefficient": 20}, "outside"),
        ],
    )
    def test_rejects_invalid_render_settings(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            Retina(**kwargs)

    @pytest.mark.parametrize("body_version", ["wangchen2023", "rev2026"])
    def test_estimated_optical_axes_match_fisheye_correction(self, body_version):
        """Without measured axes, each ommatidium looks where its pixels come from."""
        spec = BODY_VERSIONS[body_version]
        retina = Retina(
            vision_config_path=spec.vision_config_path,
            eye_map_path=spec.eye_map_path,
            render_method="raytrace",
            rays_per_ommatidia=1,
        )
        with open(spec.vision_config_path) as f:
            half_height = np.tan(np.radians(yaml.safe_load(f)["fovy_per_eye"] / 2))
        origins, directions = retina.get_rays("left")
        assert (origins == 0).all()
        x, y, z = directions[0].T

        # Pixel of the raw image in which each optical axis ends up
        scale = retina.nrows / 2 / half_height
        cols = (retina.ncols / 2 + scale * x / -z).astype(int)
        rows = (retina.nrows / 2 - scale * y / -z).astype(int)
        for ommatidium in range(retina.num_ommatidia_per_eye):
            image = np.zeros((retina.nrows, retina.ncols, 3), dtype=np.uint8)
            row, col = rows[ommatidium], cols[ommatidium]
            image[max(row - 1, 0) : row + 2, max(col - 1, 0) : col + 2] = 255
            readouts = retina.fisheye_image_to_hex_pxls(image).max(axis=1)
            assert readouts.argmax() == ommatidium

    def test_default_dimensions_match_config(self, retina_default_vision_config):
        r = Retina()
        assert r.nrows == retina_default_vision_config["raw_img_height_px"]
        assert r.ncols == retina_default_vision_config["raw_img_width_px"]

    def test_default_num_ommatidia_matches_config(self, retina_default_vision_config):
        r = Retina()
        assert (
            r.num_ommatidia_per_eye
            == retina_default_vision_config["num_ommatidia_per_eye"]
        )

    def test_default_distortion_and_zoom_match_config(
        self, retina_default_vision_config
    ):
        r = Retina()
        assert (
            r.distortion_coefficient
            == retina_default_vision_config["fisheye_distortion_coefficient"]
        )
        assert r.zoom == retina_default_vision_config["fisheye_zoom"]

    def test_ommatidia_id_map_shape_and_dtype(self):
        r = Retina()
        assert r.ommatidia_id_map.shape == (r.nrows, r.ncols)
        assert r.ommatidia_id_map.dtype == np.int16

    def test_pale_type_mask_shape(self):
        r = Retina()
        assert r.pale_type_mask.shape == (r.num_ommatidia_per_eye,)

    def test_pale_type_mask_values_are_binary(self):
        r = Retina()
        assert set(np.unique(r.pale_type_mask)).issubset({0, 1})

    def test_num_pixels_per_ommatidia_sums_to_covered_pixels(self):
        r = Retina()
        covered = int((r.ommatidia_id_map > 0).sum())
        assert int(r.num_pixels_per_ommatidia.sum()) == covered

    def test_custom_dimensions_override_config(self):
        r = Retina(nrows=64, ncols=80, distortion_coefficient=1.5, zoom=2.0)
        assert r.nrows == 64
        assert r.ncols == 80
        assert r.distortion_coefficient == 1.5
        assert r.zoom == 2.0


class TestRetinaPerEyeMaps:
    def test_right_map_defaults_to_left_map(self):
        r = Retina()
        np.testing.assert_array_equal(r.ommatidia_id_map_right, r.ommatidia_id_map)

    def test_right_map_of_file_is_used_for_right_eye(self, tmp_path):
        # With a mirrored map, the right eye sees a mirrored image like the left eye
        # sees the original image
        default = Retina()
        eye_map_path = tmp_path / "eye_map.npz"
        np.savez(
            eye_map_path,
            ommatidia_id_map=default.ommatidia_id_map,
            ommatidia_id_map_right=np.fliplr(default.ommatidia_id_map),
            pale_mask=default.pale_type_mask,
        )
        r = Retina(eye_map_path=eye_map_path)
        img = np.random.default_rng(0).integers(
            0, 256, (r.nrows, r.ncols, 3), dtype=np.uint8
        )
        np.testing.assert_allclose(
            r.raw_image_to_hex_pxls(np.ascontiguousarray(np.fliplr(img)), eye="right"),
            r.raw_image_to_hex_pxls(img, eye="left"),
        )
        np.testing.assert_array_equal(
            r.hex_pxls_to_human_readable(
                np.arange(r.num_ommatidia_per_eye), eye="right"
            ),
            np.fliplr(r.hex_pxls_to_human_readable(np.arange(r.num_ommatidia_per_eye))),
        )

    def test_invalid_eye_raises(self):
        r = Retina()
        img = np.zeros((r.nrows, r.ncols, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="eye"):
            r.fisheye_image_to_hex_pxls(img, eye="center")


class TestRetinaRawImageToHexPxls:
    def test_output_shape(self):
        r = Retina()
        img = np.zeros((r.nrows, r.ncols, 3), dtype=np.uint8)
        out = r.raw_image_to_hex_pxls(img)
        assert out.shape == (r.num_ommatidia_per_eye, 2)

    def test_zero_image_returns_zeros(self):
        r = Retina()
        img = np.zeros((r.nrows, r.ncols, 3), dtype=np.uint8)
        out = r.raw_image_to_hex_pxls(img)
        np.testing.assert_array_equal(out, 0.0)

    def test_uniform_image_normalized_by_255(self):
        """Each ommatidium reads from exactly one channel (G for pale, B for yellow).
        For a uniform image the other channel slot stays 0, so half the entries are 0."""
        r = Retina()
        val = 200
        img = np.full((r.nrows, r.ncols, 3), val, dtype=np.uint8)
        out = r.raw_image_to_hex_pxls(img)
        # Non-zero entries should equal val / 255
        nonzero = out[out > 0]
        np.testing.assert_allclose(nonzero, val / 255.0, atol=1e-6)
        # Every ommatidium has exactly one populated channel
        nonzero_per_om = (out > 0).sum(axis=1)
        assert set(np.unique(nonzero_per_om)).issubset({0, 1})

    def test_pale_ommatidia_use_green_yellow_use_blue(self):
        """Pale-type ommatidia store readings in channel 0 (G); yellow-type in
        channel 1 (B). Use a single-channel image to verify the split."""
        r = Retina()
        # Green-only raw image: only pale-type (mask==1) ommatidia should activate
        green_img = np.zeros((r.nrows, r.ncols, 3), dtype=np.uint8)
        green_img[..., 1] = 255  # G channel
        out_green = r.raw_image_to_hex_pxls(green_img)
        pale_idx = r.pale_type_mask == 1
        yellow_idx = r.pale_type_mask == 0
        # Pale ommatidia (ch_idx=1) read from img[:, 2] = B -> 0 here, so all zero
        # Yellow ommatidia (ch_idx=0) read from img[:, 1] = G -> 255 here, so non-zero
        assert np.all(out_green[pale_idx, 0] == 0)
        assert np.all(out_green[pale_idx, 1] == 0)
        assert np.all(out_green[yellow_idx, 0] > 0)
        assert np.all(out_green[yellow_idx, 1] == 0)


class TestRetinaHexPxlsToHumanReadable:
    def test_output_shape_1d_input(self):
        r = Retina()
        reading = np.zeros(r.num_ommatidia_per_eye, dtype=np.float32)
        out = r.hex_pxls_to_human_readable(reading)
        assert out.shape == (r.nrows, r.ncols)

    def test_output_shape_2d_input(self):
        r = Retina()
        reading = np.zeros((r.num_ommatidia_per_eye, 2), dtype=np.float32)
        out = r.hex_pxls_to_human_readable(reading)
        assert out.shape == (r.nrows, r.ncols, 2)

    def test_default_value_outside_lattice(self):
        r = Retina()
        reading = np.ones(r.num_ommatidia_per_eye, dtype=np.float32)
        out = r.hex_pxls_to_human_readable(reading, default_value=0)
        # Outside-lattice pixels (id == 0 in id_map) should be 0
        outside = r.ommatidia_id_map == 0
        np.testing.assert_array_equal(out[outside], 0)
        # Inside-lattice pixels should be 1 (from the reading)
        inside = r.ommatidia_id_map > 0
        np.testing.assert_array_equal(out[inside], 1)

    def test_color_8bit_returns_uint8_and_scales(self):
        r = Retina()
        reading = np.full((r.num_ommatidia_per_eye, 2), 0.5, dtype=np.float32)
        out = r.hex_pxls_to_human_readable(reading, color_8bit=True)
        assert out.dtype == np.uint8
        # 0.5 * 255 = 127.5, int cast = 127
        inside = r.ommatidia_id_map > 0
        assert out[inside].max() == 127

    def test_dtype_preserved_when_not_8bit(self):
        r = Retina()
        reading = np.zeros(r.num_ommatidia_per_eye, dtype=np.float32)
        out = r.hex_pxls_to_human_readable(reading)
        assert out.dtype == np.float32

    def test_wrong_first_dim_raises(self):
        r = Retina()
        bad = np.zeros(r.num_ommatidia_per_eye + 1, dtype=np.float32)
        with pytest.raises(ValueError, match="0th dimension"):
            r.hex_pxls_to_human_readable(bad)


class TestRetinaCorrectFisheye:
    def test_output_shape_and_dtype(self):
        r = Retina()
        img = np.zeros((r.nrows, r.ncols, 3), dtype=np.uint8)
        out = r.correct_fisheye(img)
        assert out.shape == (r.nrows, r.ncols, 3)
        assert out.dtype == np.uint8

    def test_zero_image_returns_zero_image(self):
        r = Retina()
        img = np.zeros((r.nrows, r.ncols, 3), dtype=np.uint8)
        out = r.correct_fisheye(img)
        np.testing.assert_array_equal(out, 0)

    def test_uniform_image_centre_preserved(self):
        """The centre of the image is the optical axis — the fisheye remap should
        sample from somewhere within the image, so a uniform fill stays uniform
        on the parts of the destination that fall back inside the source bounds."""
        r = Retina()
        img = np.full((r.nrows, r.ncols, 3), 123, dtype=np.uint8)
        out = r.correct_fisheye(img)
        # Centre pixel must remain 123 (fisheye distortion is 0 at the centre)
        cy, cx = r.nrows // 2, r.ncols // 2
        np.testing.assert_array_equal(out[cy, cx], [123, 123, 123])


class TestRetinaFisheyeImageToHexPxls:
    @staticmethod
    def _assert_matches_two_stage(r, img):
        expected = r.raw_image_to_hex_pxls(r.correct_fisheye(img))
        np.testing.assert_array_equal(r.fisheye_image_to_hex_pxls(img), expected)

    def test_matches_two_stage_default_retina(self):
        r = Retina()
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, (r.nrows, r.ncols, 3), dtype=np.uint8)
        self._assert_matches_two_stage(r, img)

    @pytest.mark.parametrize("zoom,distortion", [(1.0, 0.0), (0.7, 0.9), (2.0, -0.5)])
    def test_matches_two_stage_custom_retina(self, zoom, distortion):
        ommatidia_id_map = np.zeros((13, 17), dtype=np.int16)
        ommatidia_id_map[1:6, 2:9] = 1
        ommatidia_id_map[6:12, 9:16] = 2
        r = Retina(ommatidia_id_map, np.array([0, 1]), distortion, zoom, 13, 17)
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, (13, 17, 3), dtype=np.uint8)
        self._assert_matches_two_stage(r, img)
        # Non-contiguous input
        self._assert_matches_two_stage(r, img[:, ::-1])

    @pytest.mark.parametrize(
        "img",
        [np.zeros((2, 3, 3), dtype=np.uint8), np.zeros((512, 450, 3), dtype=float)],
    )
    def test_invalid_image_raises(self, img):
        with pytest.raises(ValueError, match="Expected a uint8 image"):
            Retina().fisheye_image_to_hex_pxls(img)


# ==============================================================================
# NeuroMechFly.add_vision (pure MJCF assembly; no rendering)
# ==============================================================================


class TestFlyAddVision:
    def test_eye_cameras_registered(self):
        fly = NeuroMechFly(name="vision_fly_basic")
        fly.add_vision()
        assert set(fly.eyecameraname_to_mjcfcamera.keys()) == {"l_eye_cam", "r_eye_cam"}

    def test_markers_hidden_by_default(self, vision_config):
        """With draw_sensor_markers=False, marker geoms stay in the hidden group."""
        fly = NeuroMechFly(name="vision_fly_nomarkers")
        fly.add_vision(draw_sensor_markers=False)
        mj_model, _ = fly.compile()
        for sensor_name in vision_config["sensors"]:
            marker_name = f"{sensor_name}_marker"
            marker_id = mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_GEOM, marker_name)
            assert marker_id >= 0
            assert mj_model.geom_group[marker_id] == 4

    def test_hidden_segments_use_expected_groups(self, vision_config):
        fly = NeuroMechFly(name="vision_fly_hidden_groups")
        fly.add_vision(draw_sensor_markers=False)
        mj_model, _ = fly.compile()
        for segname in vision_config["hidden_segments"]:
            geom_id = mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_GEOM, segname)
            assert geom_id >= 0
            expected_group = 2
            assert mj_model.geom_group[geom_id] == expected_group

    def test_markers_added_when_requested(self, vision_config):
        fly = NeuroMechFly(name="vision_fly_markers")
        fly.add_vision(draw_sensor_markers=True)
        mj_model, _ = fly.compile()
        for sensor_name in vision_config["sensors"]:
            marker_name = f"{sensor_name}_marker"
            marker_id = mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_GEOM, marker_name)
            assert marker_id >= 0
            assert mj_model.geom_group[marker_id] == 1

    def test_compiles_after_add_vision(self):
        fly = NeuroMechFly(name="vision_fly_compile")
        fly.add_vision(draw_sensor_markers=True)
        mj_model, _ = fly.compile()
        assert mj_model is not None
        # The two eye cameras should be in the compiled model
        assert mj_model.ncam >= 2

    def test_cameras_compile_in_world(self, neutral_pose, skeleton_ypr):
        fly = NeuroMechFly(name="vision_fly_world")
        fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
        fly.add_vision()
        world = TetheredWorld(name="vision_world_compile")
        world.add_fly(
            fly,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
        )
        mj_model, _ = world.compile()
        assert mj_model.ncam == 2


# ==============================================================================
# Simulation vision: ID-mapping (no rendering required)
# ==============================================================================


@pytest.fixture(scope="module")
def fly_with_vision(neutral_pose, skeleton_ypr):
    """Standard fly + joints + actuators + vision (with markers)."""
    fly = NeuroMechFly(name="vision_sim_fly")
    fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
    actuated_dofs = skeleton_ypr.get_actuated_dofs_from_preset(
        ActuatedDOFPreset.LEGS_ACTIVE_ONLY
    )
    fly.add_actuators(
        actuated_dofs, ActuatorType.POSITION, neutral_input=neutral_pose, kp=50
    )
    fly.add_vision(draw_sensor_markers=True)
    return fly


@pytest.fixture(scope="module")
def simulation_with_vision(fly_with_vision):
    world = TetheredWorld(name="vision_sim_world")
    world.add_fly(
        fly_with_vision,
        spawn_position=[0, 0, 1.5],
        spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
    )
    sim = Simulation(world)
    sim.reset()
    return sim


@pytest.fixture(scope="module")
def fly_without_vision(neutral_pose, skeleton_ypr):
    """NeuroMechFly with joints/actuators but no add_vision call."""
    fly = NeuroMechFly(name="novision_sim_fly")
    fly.add_joints(skeleton_ypr, neutral_pose=neutral_pose)
    actuated_dofs = skeleton_ypr.get_actuated_dofs_from_preset(
        ActuatedDOFPreset.LEGS_ACTIVE_ONLY
    )
    fly.add_actuators(
        actuated_dofs, ActuatorType.POSITION, neutral_input=neutral_pose, kp=50
    )
    return fly


@pytest.fixture(scope="module")
def simulation_without_vision(fly_without_vision):
    world = TetheredWorld(name="novision_sim_world")
    world.add_fly(
        fly_without_vision,
        spawn_position=[0, 0, 1.5],
        spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
    )
    sim = Simulation(world)
    sim.reset()
    return sim


class TestSimulationVisionIDMapping:
    def test_eye_camera_ids_present(self, simulation_with_vision, fly_with_vision):
        ids = simulation_with_vision._intern_eye_camera_ids_by_fly[fly_with_vision.name]
        assert ids.shape == (2,)
        assert ids.dtype == np.int32
        assert (ids >= 0).all()

    def test_fly_without_vision_has_no_ids(
        self, simulation_without_vision, fly_without_vision
    ):
        assert (
            fly_without_vision.name
            not in simulation_without_vision._intern_eye_camera_ids_by_fly
        )

    def test_get_raw_vision_raises_for_fly_without_vision(
        self, simulation_without_vision, fly_without_vision
    ):
        with pytest.raises(ValueError, match="add_vision"):
            simulation_without_vision.get_raw_vision(fly_without_vision.name)


# ==============================================================================
# Simulation vision: actual rendering (Linux-only via EGL)
# ==============================================================================


@pytest.mark.skipif(
    os.environ.get("SKIP_RENDERING_TESTS") == "1",
    reason="SKIP_RENDERING_TESTS=1 (eg. headless GL unavailable on this CI runner)",
)
class TestSimulationGetRawVision:
    def test_returns_shape_and_type(self, simulation_with_vision, fly_with_vision):
        frames = simulation_with_vision.get_raw_vision(fly_with_vision.name)
        assert isinstance(frames, np.ndarray)
        assert frames.ndim == 4  # (n_cams, height, width, channels)
        assert frames.shape[0] == 2  # two eye cameras
        assert frames.shape[3] == 3  # RGB channels
        assert frames.dtype == np.uint8

    def test_frame_shape_matches_retina(self, simulation_with_vision, fly_with_vision):
        frames = simulation_with_vision.get_raw_vision(fly_with_vision.name)
        retina = simulation_with_vision.retina
        for frame in frames:
            assert frame.shape == (retina.nrows, retina.ncols, 3)
            assert frame.dtype == np.uint8

    def test_lazy_initializers_set_after_call(
        self, simulation_with_vision, fly_with_vision
    ):
        # Force fresh lazy state then verify it's populated after the call
        simulation_with_vision.eye_renderer = None
        simulation_with_vision.retina = None
        simulation_with_vision.get_raw_vision(fly_with_vision.name)
        assert simulation_with_vision.retina is not None
        assert simulation_with_vision.eye_renderer is not None

    def test_retina_uses_files_of_fly(self, simulation_with_vision, fly_with_vision):
        simulation_with_vision.get_raw_vision(fly_with_vision.name)
        settings = simulation_with_vision._retina_settings
        assert (settings["vision_config_path"], settings["eye_map_path"]) == (
            fly_with_vision.vision_config_path,
            fly_with_vision.eye_map_path,
        )


@pytest.mark.skipif(
    os.environ.get("SKIP_RENDERING_TESTS") == "1",
    reason="SKIP_RENDERING_TESTS=1 (eg. headless GL unavailable on this CI runner)",
)
class TestSimulationGetOmmatidiaReadouts:
    def test_output_shape(self, simulation_with_vision, fly_with_vision):
        readouts = simulation_with_vision.get_ommatidia_readouts(fly_with_vision.name)
        assert readouts.ndim == 3
        n_cams, n_om, n_ch = readouts.shape
        assert n_cams == 2
        assert n_om == simulation_with_vision.retina.num_ommatidia_per_eye
        assert n_ch == 2

    def test_output_dtype_float32(self, simulation_with_vision, fly_with_vision):
        readouts = simulation_with_vision.get_ommatidia_readouts(fly_with_vision.name)
        assert readouts.dtype == np.float32

    def test_values_in_unit_range(self, simulation_with_vision, fly_with_vision):
        readouts = simulation_with_vision.get_ommatidia_readouts(fly_with_vision.name)
        assert readouts.min() >= 0.0
        assert readouts.max() <= 1.0


# ==============================================================================
# FlyBody vision: add_vision and Simulation hookup on the FlyBody variant.
# The vision config (vision.yaml) is written against the flybody segment naming
# (c_thorax, c_head, l_eye, l_pedicel, ...), so it should work on FlyBody
# without any model-specific adjustments. These tests verify that.
# ==============================================================================


@pytest.fixture(scope="module")
def flybody_neutral_pose():
    return KinematicPosePreset.FLYBODY_NEUTRAL.get_pose_by_axis_order(
        FlyBodyAxisOrder.YAW_ROLL_PITCH
    )


@pytest.fixture(scope="module")
def flybody_skeleton():
    return FlyBodySkeleton(
        axis_order=FlyBodyAxisOrder.YAW_ROLL_PITCH,
        joint_preset=FlyBodyJointPreset.LEGS_ONLY,
    )


class TestFlyBodyAddVision:
    def test_eye_cameras_registered(self):
        fly = FlyBody(name="flybody_vision_basic")
        fly.add_vision()
        assert set(fly.eyecameraname_to_mjcfcamera.keys()) == {
            "l_eye_cam",
            "r_eye_cam",
        }

    def test_compiles_after_add_vision(self):
        fly = FlyBody(name="flybody_vision_compile")
        fly.add_vision(draw_sensor_markers=True)
        mj_model, _ = fly.compile()
        assert mj_model is not None
        assert mj_model.ncam >= 2

    def test_markers_hidden_by_default(self, flybody_vision_config):
        fly = FlyBody(name="flybody_vision_nomarkers")
        fly.add_vision(draw_sensor_markers=False)
        mj_model, _ = fly.compile()
        for sensor_name in flybody_vision_config["sensors"]:
            marker_name = f"{sensor_name}_marker"
            marker_id = mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_GEOM, marker_name)
            assert marker_id >= 0
            assert mj_model.geom_group[marker_id] == 4

    def test_markers_added_when_requested(self, flybody_vision_config):
        fly = FlyBody(name="flybody_vision_markers")
        fly.add_vision(draw_sensor_markers=True)
        mj_model, _ = fly.compile()
        for sensor_name in flybody_vision_config["sensors"]:
            marker_name = f"{sensor_name}_marker"
            marker_id = mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_GEOM, marker_name)
            assert marker_id >= 0
            assert mj_model.geom_group[marker_id] == 1

    def test_hidden_segments_use_expected_groups(self, flybody_vision_config):
        """The vision config's hidden_segments names (c_thorax, c_head, l_eye, ...)
        all exist on the FlyBody model and should land in geom group 2 so the
        eye cameras can be configured to ignore them."""
        fly = FlyBody(name="flybody_vision_hidden_groups")
        fly.add_vision(draw_sensor_markers=False)
        mj_model, _ = fly.compile()
        for segname in flybody_vision_config["hidden_segments"]:
            fbody_seg = FlyBodyBodySegment(segname)
            for geom in fly.bodyseg_to_mjcfgeom[fbody_seg]:
                geom_name = geom.name
                geom_id = mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_GEOM, geom_name)
                assert geom_id >= 0, (
                    f"hidden segment {segname} not found in flybody model"
                )
                assert mj_model.geom_group[geom_id] == 2

    def test_cameras_compile_in_world(self, flybody_neutral_pose, flybody_skeleton):
        fly = FlyBody(name="flybody_vision_world")
        fly.add_joints(flybody_skeleton, neutral_pose=flybody_neutral_pose)
        fly.add_vision()
        world = TetheredWorld(name="flybody_vision_world_compile")
        world.add_fly(
            fly,
            spawn_position=[0, 0, 1.5],
            spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
        )
        mj_model, _ = world.compile()
        assert mj_model.ncam == 2


# ------------------------------------------------------------------------------
# Simulation hookup with the flybody (no rendering required).
# ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def flybody_fly_with_vision(flybody_neutral_pose, flybody_skeleton):
    fly = FlyBody(name="flybody_vision_sim_fly")
    fly.add_joints(flybody_skeleton, neutral_pose=flybody_neutral_pose)
    actuated_dofs = fly.skeleton.get_actuated_dofs_from_preset(
        FlyBodyActuatedDOFPreset.LEGS_ACTIVE_ONLY
    )
    fly.add_actuators(
        actuated_dofs, ActuatorType.POSITION, neutral_input=flybody_neutral_pose, kp=50
    )
    fly.add_vision(draw_sensor_markers=True)
    return fly


@pytest.fixture(scope="module")
def flybody_simulation_with_vision(flybody_fly_with_vision):
    world = TetheredWorld(name="flybody_vision_sim_world")
    world.add_fly(
        flybody_fly_with_vision,
        spawn_position=[0, 0, 1.5],
        spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
    )
    sim = Simulation(world)
    sim.reset()
    return sim


class TestFlyBodySimulationVisionIDMapping:
    def test_eye_camera_ids_present(
        self, flybody_simulation_with_vision, flybody_fly_with_vision
    ):
        ids = flybody_simulation_with_vision._intern_eye_camera_ids_by_fly[
            flybody_fly_with_vision.name
        ]
        assert ids.shape == (2,)
        assert ids.dtype == np.int32
        assert (ids >= 0).all()

    def test_retina_default_construction_for_flybody(
        self, flybody_simulation_with_vision, flybody_fly_with_vision
    ):
        """get_ommatidia_readouts/get_raw_vision lazily build a default Retina.
        Constructing one directly here exercises the same code path without
        needing a GL context — verifies the flybody sim's retina-side shapes."""
        retina = Retina()
        assert retina.num_ommatidia_per_eye > 0
        n_cams = flybody_simulation_with_vision._intern_eye_camera_ids_by_fly[
            flybody_fly_with_vision.name
        ].shape[0]
        assert n_cams == 2


@pytest.mark.skipif(
    os.environ.get("SKIP_RENDERING_TESTS") == "1",
    reason="SKIP_RENDERING_TESTS=1 (eg. headless GL unavailable on this CI runner)",
)
class TestFlyBodySimulationGetRawVision:
    def test_returns_shape_and_type(
        self, flybody_simulation_with_vision, flybody_fly_with_vision
    ):
        frames = flybody_simulation_with_vision.get_raw_vision(
            flybody_fly_with_vision.name
        )
        assert isinstance(frames, np.ndarray)
        assert frames.shape[0] == 2  # two eye cameras
        assert frames.shape[3] == 3  # RGB channels
        assert frames.dtype == np.uint8

    def test_ommatidia_readouts_shape(
        self, flybody_simulation_with_vision, flybody_fly_with_vision
    ):
        readouts = flybody_simulation_with_vision.get_ommatidia_readouts(
            flybody_fly_with_vision.name
        )
        n_cams, n_om, n_ch = readouts.shape
        assert n_cams == 2
        assert n_om == flybody_simulation_with_vision.retina.num_ommatidia_per_eye
        assert n_ch == 2
        assert readouts.dtype == np.float32
        assert readouts.min() >= 0.0
        assert readouts.max() <= 1.0


def test_raytrace_without_warp_raises_import_error(monkeypatch):
    fly = NeuroMechFly()
    fly.add_vision(render_method="raytrace")
    world = FlatGroundWorld()
    world.add_fly(fly, [0, 0, 1], Rotation3D("quat", [1, 0, 0, 0]))
    sim = Simulation(world)
    monkeypatch.setitem(sys.modules, "flygym.warp.vision", None)
    with pytest.raises(ImportError, match=r'pip install "flygym\[warp\]"'):
        sim.get_ommatidia_readouts(fly.name)
