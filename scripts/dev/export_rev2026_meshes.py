"""Export the `rev2026` NeuroMechFly fullsize meshes from `neuromechfly.blend`.

This is a one-off maintenance script, not part of the runtime package. The
`rev2026` body is built in the internal `neuromechfly-model` repo, whose segment
meshes exist only as objects in `neuromechfly.blend` (Blender 5.2). This script
turns them into the STL set that flygym loads for `body_version="rev2026"`.

It runs in two steps:

    # 1. In Blender 5.2: dump every segment mesh (in its body frame, mm) to .npz
    blender -b /path/to/neuromechfly.blend --factory-startup \
        --python scripts/dev/export_rev2026_meshes.py -- dump RAW.npz

    # 2. In flygym's environment: post-process and write the STLs
    python scripts/dev/export_rev2026_meshes.py write RAW.npz OUT_DIR \
        --blend /path/to/neuromechfly.blend --source-commit <neuromechfly-model sha>

Step 2 does the following:

- Keeps the left and midline segments only. flygym mirrors the right side from
  the left at load time (a y-flip in each segment frame).
- Recenters each midline part (thorax, head, rostrum, haustellum, abdominal
  segments) so that its plane of mirror symmetry is y = 0 of its frame. The
  `neuromechfly-model` meshes are exactly symmetric, but about planes up to 8 um
  off y = 0 (inherited from the 2022 meshes), so a y-flip would misplace the
  right side relative to the body. The head's transform is also applied to the
  left eye and antenna, so they keep their place on the head.
- Splits each fused `*_trochanterfemur` into `*_trochanter` and `*_femur` at the
  plane used for the `wangchen2023` simplified meshes (see
  `split_trochanterfemur_mesh.py`).
- Writes the claws and pulvilli of each left leg as `*_claws.stl` and
  `*_pulvilli.stl`, in the `*_tarsus5` frame.
- Writes binary STLs in meters (flygym scales meshes by 1000 at load time) and a
  `metadata.yaml`.

The meshes are expressed in the frames of the `rev2026` rigging, where the front
knee and tarsal pivots are moved relative to `wangchen2023`. Bristles, organs,
textures and the right-side meshes are not exported.
"""

import argparse
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np

MIDLINE = [
    "c_thorax",
    "c_head",
    "c_rostrum",
    "c_haustellum",
    "c_abdomen12",
    "c_abdomen3",
    "c_abdomen4",
    "c_abdomen5",
    "c_abdomen6",
]
# Left segments attached to the head; they follow the head's recentering.
HEAD_CHILDREN = ["l_eye", "l_pedicel", "l_funiculus", "l_arista"]
LEGS = ["lf", "lm", "lh"]
LEG_LINKS = ["coxa", "trochanterfemur", "tibia"] + [f"tarsus{i}" for i in range(1, 6)]
OTHER_LEFT = ["l_eye", "l_pedicel", "l_funiculus", "l_arista", "l_haltere", "l_wing"]
STL_SCALE = 1000  # flygym STLs are in meters; the blend file is in mm


def dump(out_path: str) -> None:
    """Blender step: write each fly mesh's vertices (mm, body frame) and faces."""
    import bpy

    data = {}
    for ob in bpy.data.objects:
        collections = {c.name for c in ob.users_collection}
        if ob.type != "MESH" or not collections & {"fly", "claws"}:
            continue
        mesh = ob.data
        mesh.calc_loop_triangles()
        verts = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", verts)
        faces = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", faces)
        data[f"{ob.name}/v"] = verts.reshape(-1, 3)
        data[f"{ob.name}/f"] = faces.reshape(-1, 3)
    np.savez(out_path, **data)
    print(f"Dumped {len(data) // 2} meshes to {out_path}")


def symmetry_transform(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """4x4 rigid transform that maps a mirror-symmetric mesh's plane of symmetry
    onto y = 0 (smallest rotation, then a shift along y).

    The plane is fitted by minimizing the distance from the reflected surface to
    the surface itself (as `nmf3d.meshfix.mirror_plane` in `neuromechfly-model`).
    """
    import trimesh
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree

    mesh = trimesh.Trimesh(verts, faces, process=False)
    points = trimesh.sample.sample_surface(mesh, 20_000, seed=0)[0]
    tree = cKDTree(trimesh.sample.sample_surface(mesh, 200_000, seed=1)[0])

    def plane(params):
        ax, az, offset = params
        normal = np.array(
            [np.sin(az), np.cos(ax) * np.cos(az), np.sin(ax) * np.cos(az)]
        )
        return normal, offset

    def cost(params):
        normal, offset = plane(params)
        reflected = points - 2 * (points @ normal - offset)[:, None] * normal
        return np.mean(np.minimum(tree.query(reflected)[0], 0.03) ** 2)

    fits = [
        minimize(cost, [0.0, 0.0, d0], method="Nelder-Mead", options={"xatol": 1e-7})
        for d0 in (-0.01, 0.0, 0.01)
    ]
    normal, offset = plane(min(fits, key=lambda r: r.fun).x)
    axis = np.cross(normal, [0.0, 1.0, 0.0])
    sin, cos = np.linalg.norm(axis), normal[1]
    rot = np.eye(3)
    if sin > 1e-12:
        k = axis / sin
        kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        rot = np.eye(3) + sin * kx + (1 - cos) * kx @ kx
    transform = np.eye(4)
    transform[:3, :3] = rot
    transform[1, 3] = -offset
    return transform


def apply(transform: np.ndarray, verts: np.ndarray) -> np.ndarray:
    return verts @ transform[:3, :3].T + transform[:3, 3]


def mirror_residual_um(verts: np.ndarray, faces: np.ndarray) -> float:
    """Median distance (um) from the y-flipped surface to the surface."""
    import trimesh

    mesh = trimesh.Trimesh(verts, faces, process=False)
    points = trimesh.sample.sample_surface(mesh, 5000, seed=2)[0] * [1, -1, 1]
    _, dist, _ = trimesh.proximity.closest_point(mesh, points)
    return float(np.median(dist) * 1000)


def head_frames(rigging: dict) -> dict[str, np.ndarray]:
    """Frames (4x4, mm) of the head's left children relative to the head, at the
    zero pose."""
    from scipy.spatial.transform import Rotation

    parents = {
        "l_eye": "c_head",
        "l_pedicel": "c_head",
        "l_funiculus": "l_pedicel",
        "l_arista": "l_funiculus",
    }
    frames = {"c_head": np.eye(4)}
    for seg in HEAD_CHILDREN:
        local = np.eye(4)
        w, x, y, z = rigging[seg]["quat"]
        local[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
        local[:3, 3] = rigging[seg]["pos"]
        frames[seg] = frames[parents[seg]] @ local
    return frames


def write(
    raw_path: Path, out_dir: Path, blend_path: Path | None, source_commit: str
) -> None:
    """flygym step: recenter, split and write the STL set."""
    import trimesh
    import yaml

    from flygym import assets_dir

    raw = np.load(raw_path)
    meshes = {
        key[:-2]: (raw[key], raw[key[:-2] + "/f"])
        for key in raw.files
        if key[-2:] == "/v"
    }
    rigging = yaml.safe_load(
        (
            assets_dir / "model/neuromechfly/rigging_separate_trochanterfemur.yaml"
        ).read_text()
    )
    split_script = Path(__file__).with_name("split_trochanterfemur_mesh.py")
    spec = importlib.util.spec_from_file_location("split_tf", split_script)
    split_tf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(split_tf)

    out = {}
    print("Recentering midline parts (offset and tilt of the symmetry plane):")
    for seg in MIDLINE:
        verts, faces = meshes[seg]
        transform = symmetry_transform(verts, faces)
        tilt = np.degrees(np.arccos(np.clip(transform[1, 1], -1, 1)))
        new_verts = apply(transform, verts)
        print(
            f"  {seg:14s} shift {transform[1, 3] * 1000:+6.2f} um, tilt {tilt:.3f} deg,"
            f" mirror residual after {mirror_residual_um(new_verts, faces):.3f} um"
        )
        out[seg] = (new_verts, faces)
        if seg == "c_head":
            frames = head_frames(rigging)
            for child in HEAD_CHILDREN:
                frame = frames[child]
                local = np.linalg.inv(frame) @ transform @ frame
                out[child] = (apply(local, meshes[child][0]), meshes[child][1])

    for seg in OTHER_LEFT:
        out.setdefault(seg, meshes[seg])

    simplified_dir = assets_dir / "model/neuromechfly/meshes/simplified_max2000faces"
    for leg in LEGS:
        for link in LEG_LINKS:
            if link != "trochanterfemur":
                out[f"{leg}_{link}"] = meshes[f"{leg}_{link}"]
        out[f"{leg}_claws"] = meshes[f"{leg}_tarsus5_claws"]
        out[f"{leg}_pulvilli"] = meshes[f"{leg}_tarsus5_pulvilli"]

        femur_pos = np.array(rigging[f"{leg}_femur"]["pos"])
        origin, normal = split_tf.find_seam_plane(
            trimesh.load(simplified_dir / f"{leg}_trochanter.stl"),
            trimesh.load(simplified_dir / f"{leg}_femur.stl"),
            femur_pos,
        )
        fused = trimesh.Trimesh(*meshes[f"{leg}_trochanterfemur"], process=False)
        fused.vertices /= STL_SCALE
        troch, femur = split_tf.split_at_plane(fused, origin, normal)
        femur.vertices -= femur_pos / STL_SCALE
        out[f"{leg}_trochanter"] = (troch.vertices * STL_SCALE, troch.faces)
        out[f"{leg}_femur"] = (femur.vertices * STL_SCALE, femur.faces)

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Writing {len(out)} meshes to {out_dir}:")
    for seg, (verts, faces) in sorted(out.items()):
        # process=False: merging nearby vertices would open the closed meshes
        mesh = trimesh.Trimesh(verts / STL_SCALE, faces, process=False)
        mesh.export(out_dir / f"{seg}.stl")
        print(
            f"  {seg:16s} {len(mesh.faces):6d} faces, watertight={mesh.is_watertight}"
        )

    blend_sha256 = (
        hashlib.sha256(blend_path.read_bytes()).hexdigest() if blend_path else None
    )
    metadata = {
        "name": "neuromechfly_rev2026_fullsize_meshes",
        "description": (
            "NeuroMechFly rev2026 body meshes: the 2022 NeuroMechFly micro-CT meshes "
            "(Lobato-Rios et al., 2022) repaired and updated in the internal "
            "neuromechfly-model repo (closed surfaces, legs pulled in to the scanned "
            "cuticle, eyes in their scanned seat, flattened and rescaled wings, "
            "abdomen girth from recordings, claws and pulvilli from flybody). "
            "Left and midline segments only; flygym mirrors the right side. Meshes "
            "are in the frames of the rev2026 rigging, in meters."
        ),
        "source": {
            "repository": "NeLy-EPFL/neuromechfly-model (internal)",
            "commit": source_commit,
            "file": "neuromechfly.blend",
            "sha256": blend_sha256,
            "export_script": "scripts/dev/export_rev2026_meshes.py",
        },
        "license": "Apache-2.0",
        "license_note": (
            "Released under Apache-2.0 with the agreement of the model's author. "
            "Claws and pulvilli are modified from flybody (Apache-2.0); see the "
            "*-LICENSE.txt files."
        ),
        "version": out_dir.name.rsplit("_", 1)[-1],
    }
    with open(out_dir / "metadata.yaml", "w") as f:
        yaml.safe_dump(metadata, f, sort_keys=False, width=88)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_dump = sub.add_parser("dump", help="run inside Blender 5.2")
    p_dump.add_argument("raw", type=Path)
    p_write = sub.add_parser("write", help="run in flygym's environment")
    p_write.add_argument("raw", type=Path)
    p_write.add_argument("out_dir", type=Path)
    p_write.add_argument("--blend", type=Path, default=None)
    p_write.add_argument("--source-commit", default="unknown")
    args = parser.parse_args(argv)
    if args.cmd == "dump":
        dump(str(args.raw))
    else:
        write(args.raw, args.out_dir, args.blend, args.source_commit)
