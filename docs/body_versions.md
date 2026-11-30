# NeuroMechFly body versions

FlyGym ships two versions of the NeuroMechFly body. Both are built from the same micro-CT scan of an adult female fly ([Lobato-Rios et al., 2022](https://doi.org/10.1038/s41592-022-01466-7)) and share their body frames, joint axes and masses, but they differ in their meshes, some joint pivots, the neutral poses and the eye cameras.

|  | `"rev2026"` (default) | `"wangchen2023"` |
| --- | --- | --- |
| Origin | Updated NeuroMechFly model built at the Neuroengineering Laboratory (2026) | NeuroMechFly v2 ([Wang-Chen et al., 2024](https://doi.org/10.1038/s41592-024-02497-y)) |
| Trochanter and femur | Separate segments (`lf_trochanter`, `lf_femur`, …) with no joint between them | One fused segment (`lf_trochanterfemur`, …) |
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

# Previous body (wangchen2023)
old_fly = NeuroMechFly(body_version="wangchen2023")
old_skeleton = Skeleton(
    axis_order="yaw_pitch_roll", joint_preset=FusedTrochanterFemurJointPreset.LEGS_ONLY
)
old_fly.add_joints(old_skeleton, neutral_pose=KinematicPosePreset.NEUTRAL)
```

The anatomy presets and constants in `flygym.anatomy` without a qualifier (`JointPreset`, `ContactBodiesPreset`, `LEG_LINKS`, `ALL_SEGMENT_NAMES`, `ALL_CONNECTED_SEGMENT_PAIRS`) describe the default body. Their `FusedTrochanterFemur*` and `*_FUSED_TROCHANTERFEMUR` counterparts describe `wangchen2023`. Preset strings, e.g. `world.add_fly(fly, ..., bodysegs_with_ground_contact="tibia_tarsus_only")`, are resolved against the preset class of the fly (`fly.CONTACT_BODIES_PRESET_CLASS`).

Use `wangchen2023` to reproduce published results or to run code tuned on it. In FlyGym, the locomotion controllers in `flygym_demo.complex_terrain` (tutorials 4a–4d and the NeuroMechFly Live game) and the GPU benchmark use it for this reason.

## What changed in `rev2026`

The `rev2026` meshes come from an updated NeuroMechFly model built at the Neuroengineering Laboratory, which repairs the 2022 meshes and checks them against the micro-CT scan and against recordings of real flies.

### Meshes

- **Closed meshes.** Every mesh is a closed, consistently oriented surface. The 2022 meshes had open seams, doubled faces, scanning debris and small holes.
- **Exactly symmetric midline parts.** The thorax, abdominal segments and rostrum were two mirror halves joined by an open seam that did not line up. Each is now its left half plus the mirror image of that half; the head and the haustellum are rebuilt the same way from their fitted plane of symmetry. Each midline part is centered on the midplane of its segment frame, so the mirrored right-side parts line up with the body.
- **Legs pulled in to the scanned cuticle.** The 2022 meshes sat 3–10 µm outside the cuticle, which made the legs about 10% too thick. The leg surfaces are moved in by the offset measured in the scan at thousands of points per segment (3–7 µm). Vertices move across the segment's axis only, so segment lengths and the rigging are unchanged.
- **Eyes in their scanned seat.** The 2022 eyes sat about 75 µm too low on the head. They are now where the scan has them (within the same eye body frames), and the eye cameras moved with them.
- **Flat wings at real flies' size.** The scanned wings were arched and curled, an artifact of the sample preparation. They are flattened (each blade within ±4 µm of a plane, veins kept) and scaled up by 7% about the hinge: relative to leg length, still flies' folded wings reach 7% farther back, and the scanned wing was short for its thorax compared with published proportions.
- **Abdomen girth from recordings.** Relative to leg length, the abdomens of recorded flies are 5.6% wider (free flies seen from below, 13 flies) and 5.1% deeper (tethered flies seen from the side, 32 flies) than the 2022 model's. The abdomen's cross-section is scaled by these factors; its length and its sculpted 2022 shape are kept.
- **Claws and pulvilli.** Each leg has claws and pulvilli (the adhesive pads) taken from flybody ([Vaxenburg et al., 2025](https://doi.org/10.1038/s41586-025-09029-4); Apache-2.0). They are oriented and placed as the claws are in the scan and scaled to the last tarsomere. They are visual only: they have no mass and no contacts (see `BaseFly.bodyseg_to_mjcfvisualgeom`); contacts and adhesion stay on the `*_tarsus5` segments.

### Joints

- **Separate trochanter and femur.** Each leg has a trochanter and a femur segment instead of a fused trochanterfemur. Biological joint presets add no DoF between them, so the leg has the same DoFs as before, under new names: the coxa-trochanterfemur joint becomes the coxa-trochanter joint, and the trochanterfemur-tibia joint becomes the femur-tibia joint. Separate segments give each its own geometry, e.g. for segmentation maps.
- **Front-knee and tarsal pivots at the joints' geometric centers.** In `wangchen2023`, a bent front knee and bent tarsi came apart at their pivots. The front-knee pivot is moved to the center of the femur's rounded end (27 µm), and each tarsal pivot to the center of the tarsomere's cross-section where it enters its parent (16–59 µm). Each move is undone at the next joint, so a straight leg is unchanged; a bent one is not. The other pivots are those of `wangchen2023`, which were placed by hand.

### Neutral poses

`rev2026` adds two neutral poses measured from tracked flies:

- `KinematicPosePreset.NEUTRAL_FREE`: flies standing on a flat floor (7 flies, about 172,000 standing frames, six-camera recordings).
- `KinematicPosePreset.NEUTRAL_TETHERED`: flies tethered on an air-supported ball (11 flies, about 6,300 standing frames, eight-camera recordings). The head is pitched down by 43°, as the tether mount holds it.

A frame counts as standing when the fly is still and all six feet are on the substrate. Each pose is the median over flies of each fly's median joint angles, fitted onto the `rev2026` body so that the feet rest on the substrate (lengths are compared in units of leg length, so the flies' size drops out). The tarsal joints are not tracked; each leg's tarsus is flexed evenly to lay it on the surface. FlyGym's copies are made left-right symmetric by averaging each joint angle with its mirrored counterpart. Antennae, wings, halteres and proboscis were not measured and stay at 0.

`KinematicPosePreset.NEUTRAL`, the neutral pose of `wangchen2023`, can also be used on `rev2026`: its DoF names are renamed automatically. `NEUTRAL_FREE` and `NEUTRAL_TETHERED` raise an error on `wangchen2023`.

### Vision

The `rev2026` eye cameras see 172° on a 1024 × 1024 px image (`wangchen2023`: 157° on 512 × 450 px) and are turned by 5.25°, so that they cover every optical axis measured in a real fly's eye (see below). Rendering both eyes therefore takes longer. The default hexagonal eye map is regenerated for these cameras and still has 721 ommatidia per eye.

## The `zhao2025` eye map

[Zhao et al. (2025)](https://doi.org/10.1038/s41586-025-09276-5) measured the position and optical axis of every lens of a fly's compound eye by micro-CT. The optional `zhao2025` eye map places 857 ommatidia per eye along the optical axes of one of their flies:

```python
fly = NeuroMechFly(eye_map="zhao2025")
```

The left eye's lenses are fitted onto the `rev2026` eye mesh (median distance to the surface 2.3 µm) and mirrored for the right eye, so each eye has its own map. Each pixel of the fisheye-corrected eye camera image is assigned to the ommatidium with the nearest optical axis, within 2.5°. Zhao et al. do not record ommatidial types, so pale and yellow ommatidia are assigned at random (30% pale), as in the hexagonal map. The map is built for the `rev2026` eye mesh and eye cameras; FlyGym checks the camera settings and raises an error for other bodies or settings.

Zhao et al.'s data are licensed under GPL-3.0, so the map is distributed as a separate package, `flygym-zhao2025-eyemap` (GPL-3.0), which FlyGym (Apache-2.0) does not install by default. Install it with:

```sh
pip install "flygym[zhao2025-eyemap]"
```

If you use this map, please cite Zhao et al. (2025) as well as NeuroMechFly. The approach (one camera per eye, with each ommatidium sampling the image around its measured optical axis) follows the closed pull request [#310](https://github.com/NeLy-EPFL/flygym/pull/310) by @et22.

## What is measured and what is not

`rev2026` follows one scanned fly and recordings of real flies where data exist, and judgment elsewhere:

- The body is one female's scan. The abdomen and haustellum keep the shapes the 2022 authors sculpted (to undo a collapse of the abdomen during sample preparation and make the body symmetric); only the abdomen's girth and the wings' size are scaled to recordings. Differences between flies and between sexes are not modeled.
- Most joint pivots are still the hand-placed ones of `wangchen2023`; only the front knees and the tarsal joints were moved.
- The shapes of the claws and pulvilli are flybody's; only the claws' position and reach come from the scan. The tarsomeres meet with flat ends, so strongly bent tarsi can show small gaps or overlaps.
- The neutral poses are medians over flies of unknown sex, fitted onto this body: the fit moves the joint angles by about 1° (median) and at most 18° (tethered femur-tibia joints).
- The `zhao2025` eye map comes from another fly's eye, fitted onto this fly's eye mesh.

## Migrating code to `rev2026`

`rev2026` is the default body. Code written for the fused anatomy breaks or changes meaning with the new default. You can either keep the previous body or move to the new one.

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
- DoF `{leg}_coxa-{leg}_trochanterfemur-{axis}` becomes `{leg}_coxa-{leg}_trochanter-{axis}`, and `{leg}_trochanterfemur-{leg}_tibia-pitch` becomes `{leg}_femur-{leg}_tibia-pitch`. `flygym.anatomy.separate_trochanterfemur_in_dof_name` renames DoF names, e.g. of recorded joint angles. Poses with fused DoF names are renamed automatically when used as a neutral pose.
- Joint angles carry over, but the moved pivots change where the feet end up when the knees and tarsi are bent (by a few tens of µm), so behavior tuned on `wangchen2023` may need retuning.
- Consider `NEUTRAL_FREE` or `NEUTRAL_TETHERED` instead of `NEUTRAL`.
- `Simulation` builds the retina from the fly's own vision files. If you create a `Retina` yourself, pass `vision_config_path=fly.vision_config_path` and `eye_map_path=fly.eye_map_path`: without them, it uses the `wangchen2023` files, which match FlyBody's eye cameras.

The `SeparateTrochanterFemur*` and `*_SEPARATE_TROCHANTERFEMUR` names added in FlyGym 2.1.1 are deprecated aliases of the unqualified names. `NeuroMechFlyWithSeparateTrochanterFemur` remains available: it is the `wangchen2023` body with separate trochanter and femur segments.
