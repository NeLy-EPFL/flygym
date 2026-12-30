# NeuroMechFly body versions

FlyGym ships two versions of the NeuroMechFly body. Both are built from the same micro-CT scan of an adult female fly ([Lobato-Rios et al., 2022](https://doi.org/10.1038/s41592-022-01466-7)) and share their body frames, joint axes and masses, but they differ in their meshes, some joint pivots, the neutral poses and the eye cameras. **We recommend new users to use the newer `rev2026` version, which is the default. The following information is only relevant for migrating from the older `wangchen2023` model.**

|  | `"rev2026"` (default) | `"wangchen2023"` |
| --- | --- | --- |
| Origin | Updated NeuroMechFly model built at the Neuroengineering Laboratory (2026) | NeuroMechFly v2 ([Wang-Chen et al., 2024](https://doi.org/10.1038/s41592-024-02497-y)) |
| Trochanter and femur | Separate segments (`lf_trochanter`, `lf_femur`, …), by default with no joint between them | One fused segment (`lf_trochanterfemur`, …) |
| Anatomy presets | `JointPreset`, `ContactBodiesPreset` | `FusedTrochanterFemurJointPreset`, `FusedTrochanterFemurContactBodiesPreset` |
| Neutral poses | `NEUTRAL_FREE`, `NEUTRAL_TETHERED` (`NEUTRAL` also works) | `NEUTRAL` |
| Claws and pulvilli | Yes (visual only) | No |
| Eye cameras | 172° field of view, 1024 × 1024 px | 157° field of view, 512 × 450 px |
| Compound eye maps | `"hexagonal"` (721 ommatidia per eye) or `"zhao2025"` (857, optional package) | `"hexagonal"` (721 ommatidia per eye) |

## Selecting a version

The version is set when creating the fly:

```python
from flygym.anatomy import FusedTrochanterFemurJointPreset, JointPreset, Skeleton
from flygym.compose import KinematicPosePreset, NeuroMechFly

# Default body (rev2026)
fly = NeuroMechFly()
skeleton = Skeleton(axis_order="yaw_pitch_roll", joint_preset=JointPreset.LEGS_ONLY)
fly.add_joints(skeleton, neutral_pose=KinematicPosePreset.NEUTRAL_FREE)

# Older body (wangchen2023)
old_fly = NeuroMechFly(body_version="wangchen2023")
old_skeleton = Skeleton(
    axis_order="yaw_pitch_roll", joint_preset=FusedTrochanterFemurJointPreset.LEGS_ONLY
)
old_fly.add_joints(old_skeleton, neutral_pose=KinematicPosePreset.NEUTRAL)
```

Preset strings, e.g. `bodysegs_with_ground_contact="tibia_tarsus_only"` in `world.add_fly`, automatically use the presets that match the fly's body.

Use `wangchen2023` to reproduce published results or to run code tuned on it. In FlyGym, the locomotion controllers in `flygym_demo.complex_terrain` (tutorials 4a–4d and the NeuroMechFly Live game) and the GPU benchmark use it for this reason.

## What changed in `rev2026`

- **Meshes:** All meshes are closed surfaces, and the midline parts are exactly symmetric. The legs, which were about 10% too thick, and the eyes, which sat about 75 µm too low, now match the scan. The wings are flattened and the wing size and abdomen girth are scaled to match recordings of real flies.
- **Claws and pulvilli:** Each leg tip has claws and pulvilli (adhesive pads) taken from flybody ([Vaxenburg et al., 2025](https://doi.org/10.1038/s41586-025-09029-4); Apache-2.0). They are visual only: contacts and adhesion stay on the `*_tarsus5` segments.
- **Trochanter and femur:** They are separate segments, but the leg has the same DoFs as before by default, under new names (see [below](#migrating-code-to-rev2026)).
- **Joint pivots:** The front-knee and tarsal pivots are moved to the joints' geometric centers (by 16–59 µm), so that the segments stay together when the joints bend.
- **Neutral poses:** `KinematicPosePreset.NEUTRAL_FREE` is measured from flies standing on a flat floor (7 flies), and `KinematicPosePreset.NEUTRAL_TETHERED` from flies tethered on an air-supported ball (11 flies), with the head pitched down by 43° as the tether holds it. Both are medians over flies, fitted onto this body and made left-right symmetric.
- **Vision:** The eye cameras have a wider field of view, which covers every optical axis measured in a real fly's eye, and a higher resolution. Rendering them therefore takes longer.

Some limitations remain:

- The body represents a single female. Differences between flies and between sexes are not modeled.
- The other joint pivots are still placed by hand, as in `wangchen2023`.
- Strongly bent tarsi can show small gaps or overlaps between segments.
- In the neutral poses, the tarsal angles are estimated, and the antennae, wings, halteres and proboscis stay at 0, because they were not tracked.

## The `zhao2025` eye map

[Zhao et al. (2025)](https://doi.org/10.1038/s41586-025-09276-5) measured the position and optical axis of every lens of a fly's compound eye. The optional `zhao2025` eye map places 857 ommatidia per eye along these axes. It comes as a separate package, because the data are licensed under GPL-3.0 (FlyGym is Apache-2.0):

```sh
pip install "flygym[zhao2025-eyemap]"
```

```python
fly = NeuroMechFly(eye_map="zhao2025")
```

The map only works with the `rev2026` body and its default eye cameras. Pale and yellow ommatidia are assigned at random (30% pale), as in the hexagonal map, because their types were not measured.

[Ray-traced vision](tutorials/9_vision.ipynb) works with all eye maps, but only this one provides the measured position and direction of every lens. With the hexagonal map, all rays start from the eye camera, and the viewing directions are derived from the map.

If you use this map, please cite Zhao et al. (2025) as well as NeuroMechFly. The approach follows pull request [#310](https://github.com/NeLy-EPFL/flygym/pull/310) by @et22.

## Migrating code to `rev2026`

Code written for the previous default body needs changes. You can either keep that body or move to the new one.

**To keep the previous body,** pass `body_version="wangchen2023"` and use the fused presets and constants:

| Before | With `body_version="wangchen2023"` |
| --- | --- |
| `JointPreset` | `FusedTrochanterFemurJointPreset` |
| `ContactBodiesPreset` | `FusedTrochanterFemurContactBodiesPreset` |
| `LEG_LINKS` | `LEG_LINKS_FUSED_TROCHANTERFEMUR` |
| `ALL_SEGMENT_NAMES` | `ALL_SEGMENT_NAMES_FUSED_TROCHANTERFEMUR` |
| `ALL_CONNECTED_SEGMENT_PAIRS` | `ALL_CONNECTED_SEGMENT_PAIRS_FUSED_TROCHANTERFEMUR` |

**To move to the new body,** keep the unqualified presets and update names that refer to the trochanterfemur:

- Segment `{leg}_trochanterfemur` becomes `{leg}_trochanter` and `{leg}_femur`.
- DoF `{leg}_coxa-{leg}_trochanterfemur-{axis}` becomes `{leg}_coxa-{leg}_trochanter-{axis}`.
- DoF `{leg}_trochanterfemur-{leg}_tibia-pitch` becomes `{leg}_femur-{leg}_tibia-pitch`.

`flygym.anatomy.separate_trochanterfemur_in_dof_name` renames DoFs for you, e.g. those of recorded joint angles. Neutral poses are renamed automatically.

Also note:

- Joint angles carry over, but the moved pivots shift the feet slightly (by a few tens of µm), so behavior tuned on `wangchen2023` may need retuning.
- Consider `NEUTRAL_FREE` or `NEUTRAL_TETHERED` instead of `NEUTRAL`.
- If you create a `Retina` yourself, pass `vision_config_path=fly.vision_config_path` and `eye_map_path=fly.eye_map_path`. Otherwise, it uses the `wangchen2023` files. `Simulation` does this for you.

The `SeparateTrochanterFemur*` and `*_SEPARATE_TROCHANTERFEMUR` names added in FlyGym 2.1.1 are deprecated aliases of the unqualified names. `NeuroMechFlyWithSeparateTrochanterFemur` remains available: it is the `wangchen2023` body with separate trochanter and femur segments.
