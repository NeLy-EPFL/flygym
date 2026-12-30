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
