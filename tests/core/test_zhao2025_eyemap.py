"""Tests for the optional Zhao et al. 2025 eye map (`NeuroMechFly(eye_map="zhao2025")`),
provided by the `flygym-zhao2025-eyemap` package."""

import os
import sys

import numpy as np
import pytest
import yaml

from flygym.anatomy import BodySegment
from flygym.compose.fly import NeuroMechFly
from flygym.compose.fly.neuromechfly import BODY_VERSIONS
from flygym.compose.world import FlatGroundWorld
from flygym.simulation import Simulation
from flygym.utils.math import Rotation3D
from flygym.vision.retina import Retina

NUM_OMMATIDIA = 857


def test_rejects_other_body_version():
    with pytest.raises(ValueError, match="rev2026"):
        NeuroMechFly(body_version="wangchen2023", eye_map="zhao2025")


def test_missing_package_raises_import_error(monkeypatch):
    # A None entry in sys.modules makes the import fail
    monkeypatch.setitem(sys.modules, "flygym_zhao2025_eyemap", None)
    with pytest.raises(ImportError, match=r'GPL-3.0.*pip install "flygym\[zhao'):
        NeuroMechFly(eye_map="zhao2025")


def test_rejects_other_camera_settings(tmp_path):
    pytest.importorskip("flygym_zhao2025_eyemap")
    with open(BODY_VERSIONS["rev2026"].vision_config_path) as f:
        vision_config = yaml.safe_load(f)
    vision_config["fovy_per_eye"] = 157
    vision_config_path = tmp_path / "vision.yaml"
    with open(vision_config_path, "w") as f:
        yaml.safe_dump(vision_config, f)

    with pytest.raises(ValueError, match="fovy_per_eye"):
        NeuroMechFly(eye_map="zhao2025", vision_config_path=vision_config_path)


@pytest.mark.skipif(
    os.environ.get("SKIP_RENDERING_TESTS") == "1",
    reason="SKIP_RENDERING_TESTS=1 (eg. headless GL unavailable on this CI runner)",
)
def test_readouts_see_floor_below_and_sky_above():
    eyemap = pytest.importorskip("flygym_zhao2025_eyemap")
    fly = NeuroMechFly(eye_map="zhao2025")
    fly.add_vision()
    world = FlatGroundWorld()
    world.add_fly(
        fly,
        spawn_position=[0, 0, 1],
        spawn_rotation=Rotation3D("quat", [1, 0, 0, 0]),
    )
    # Keep the eye bodies in the compiled model to read their orientation
    world.mjcf_root.compiler.fusestatic = False
    sim = Simulation(world)
    sim.reset()
    sim.step()  # Compute body poses before rendering

    readouts = sim.get_ommatidia_readouts(fly.name)
    assert readouts.shape == (2, NUM_OMMATIDIA, 2)
    human_readable = sim.retina.hex_pxls_to_human_readable(readouts[1], eye="right")
    assert human_readable.shape == (sim.retina.nrows, sim.retina.ncols, 2)

    # Each ommatidium has a value in one channel only (pale or yellow). The floor is
    # dark gray and the sky white.
    intensities = readouts.max(axis=2)
    lens_table = eyemap.load()
    for i, eye in enumerate(("l_eye", "r_eye")):
        eye_body = fly.bodyseg_to_mjcfbody[BodySegment(eye)].name
        eye_rotation = sim.mj_data.body(eye_body).xmat.reshape(3, 3)
        axis_z = (lens_table[f"{eye}/axis"] @ eye_rotation.T)[:, 2]
        looking_down = axis_z < -0.5
        looking_up = axis_z > 0.5
        assert looking_down.sum() > 100 and looking_up.sum() > 100
        assert intensities[i, looking_down].max() < 0.5
        assert intensities[i, looking_up].min() > 0.9


def _make_raytrace_retina(**kwargs):
    eyemap = pytest.importorskip("flygym_zhao2025_eyemap")
    return Retina(
        vision_config_path=BODY_VERSIONS["rev2026"].vision_config_path,
        eye_map_path=eyemap.EYE_MAP_PATH,
        render_method="raytrace",
        **kwargs,
    )


@pytest.mark.parametrize("fwhm", [2.0, 5.0, 12.0])
def test_rays_follow_gaussian_around_optical_axes(fwhm):
    retina = _make_raytrace_retina(rays_per_ommatidia=1000, ommatidia_fwhm=fwhm)
    axes = _make_raytrace_retina(rays_per_ommatidia=1).get_rays("left")[1][0]
    origins, directions = retina.get_rays("left")
    assert origins.shape == (NUM_OMMATIDIA, 3)
    assert directions.shape == (1000, NUM_OMMATIDIA, 3)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=-1), 1)

    # The mean of the rays is on the axis
    mean_directions = directions.mean(axis=0)
    mean_directions /= np.linalg.norm(mean_directions, axis=-1, keepdims=True)
    np.testing.assert_allclose(mean_directions, axes, atol=2e-3)

    # A 2D Gaussian has 1 - 0.5^((2r / FWHM)^2) of its mass within radius r
    angles = np.degrees(np.arccos(np.clip((directions * axes).sum(axis=-1), -1, 1)))
    for radius in (0.25 * fwhm, 0.5 * fwhm, fwhm):
        expected = 1 - 0.5 ** ((2 * radius / fwhm) ** 2)
        fraction = (angles < radius).mean(axis=0)
        np.testing.assert_allclose(fraction, expected, atol=2e-3)


def test_estimated_optical_axes_match_measured_ones():
    """The axes that are estimated for other eye maps would also be right for this one."""
    retina = _make_raytrace_retina(rays_per_ommatidia=1)
    for eye in ("left", "right"):
        measured = retina.get_rays(eye)[1][0]
        estimated = retina._estimate_optical_axes(eye)
        angles = np.degrees(
            np.arccos(np.clip((measured * estimated).sum(axis=1), -1, 1))
        )
        # Neighboring ommatidia are about 4 degrees apart
        assert np.median(angles) < 0.2
        assert angles.max() < 1.5


def test_rays_mirror_between_eyes():
    retina = _make_raytrace_retina(rays_per_ommatidia=1)
    for left, right in zip(retina.get_rays("left"), retina.get_rays("right")):
        np.testing.assert_allclose(left * [-1, 1, 1], right, atol=1e-3)


def test_raytrace_without_warp_raises_import_error(monkeypatch):
    pytest.importorskip("flygym_zhao2025_eyemap")
    fly = NeuroMechFly(eye_map="zhao2025")
    fly.add_vision(render_method="raytrace")
    world = FlatGroundWorld()
    world.add_fly(fly, [0, 0, 1], Rotation3D("quat", [1, 0, 0, 0]))
    sim = Simulation(world)
    monkeypatch.setitem(sys.modules, "flygym.warp.vision", None)
    with pytest.raises(ImportError, match=r'pip install "flygym\[warp\]"'):
        sim.get_ommatidia_readouts(fly.name)
