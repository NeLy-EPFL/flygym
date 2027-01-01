# Changelog

## Version 2.1.2

!!! info "Should I update to this version?"

    **Cost of migrating existing code**

    - **High effort** if you have controllers or policies tuned on the previous default NeuroMechFly body and want to move them to the new `rev2026` body, or tuned on FlyBody, which no longer simulates air drag by default, and whose air density and viscosity were corrected. Pass `FlyBody(enable_fluid_forces=True)` to simulate the air. They may need retuning or retraining.
    - **Medium effort** if you want to move to the `rev2026` body and your code or data refers to `trochanterfemur` segments or DoFs by name. These need to be [renamed](body_versions.md#migrating-code-to-rev2026).
    - **Low to medium effort** if your code accesses MuJoCo objects directly (e.g. `Simulation.mj_data`, `GPUSimulation.mjw_data`, or `MjSpec` elements), as some fields changed between MuJoCo 3.16 and 4.2. See "Changes" below and the [MuJoCo changelog](https://mujoco.readthedocs.io/en/stable/changelog.html).
    - **Low effort** if you want to keep the previous body: pass `body_version="wangchen2023"` and use the [`FusedTrochanterFemur*` presets](body_versions.md#migrating-code-to-rev2026). Also if you read vision from `GPUSimulation`, which now requires `add_vision(render_method="raytrace")`.
    - No change required otherwise. Note that `NeuroMechFly()` now builds the `rev2026` body, so results will differ even if your code runs as is.

    **Benefits**

    - Updated NeuroMechFly body, `rev2026`, with repaired meshes, more accurate proportions, separate trochanter and femur segments, and a more realistic appearance
    - Neutral poses measured from free and tethered flies
    - Ray-traced vision rendering, on both CPU and GPU
    - Compound eye map based on measured optical axes ([Zhao et al., 2025](https://doi.org/10.1038/s41586-025-09276-5))
    - Better and faster numerical solvers: Optional `discrete` integrator, which allows larger timesteps (~2× faster at similar accuracy when walking on flat ground); NoSlip solver on the GPU, which stops feet from slowly sliding.

    **Security**

    - Fixed a series of vulnerabilities by bumping Pillow to version 13

!!! danger "API-breaking changes"

    - **Default NeuroMechFly body**: `NeuroMechFly()` now builds the `rev2026` body. Its segment and DoF names differ from those of the previous default: each `*_trochanterfemur` segment is replaced by `*_trochanter` and `*_femur`, the coxa-trochanterfemur DoFs become coxa-trochanter DoFs, and the trochanterfemur-tibia DoF becomes the femur-tibia DoF. The eye cameras also changed (172° field of view, 1024 × 1024 px, instead of 157° and 512 × 450 px). Pass `body_version="wangchen2023"` to keep the previous body. See [Migrating code to `rev2026`](body_versions.md#migrating-code-to-rev2026).
    - **Anatomy presets and constants**: the anatomy presets and constants in `flygym.anatomy` without a qualifier now describe the default body (`NeuroMechFly(body_version="rev2026")`), which has separate trochanter and femur segments. `JointPreset`, `ContactBodiesPreset`, `LEG_LINKS`, `ALL_CONNECTED_SEGMENT_PAIRS` and `ALL_SEGMENT_NAMES`, as well as preset strings such as `Skeleton(joint_preset="legs_only")`, previously referred to the fused trochanterfemur anatomy. For the fused anatomy (`body_version="wangchen2023"`), use `FusedTrochanterFemurJointPreset`, `FusedTrochanterFemurContactBodiesPreset`, `LEG_LINKS_FUSED_TROCHANTERFEMUR`, `ALL_CONNECTED_SEGMENT_PAIRS_FUSED_TROCHANTERFEMUR` and `ALL_SEGMENT_NAMES_FUSED_TROCHANTERFEMUR`. Contact preset strings passed to `world.add_fly()` are still resolved against the fly's own preset class. The `SeparateTrochanterFemur*` and `*_SEPARATE_TROCHANTERFEMUR` names added in 2.1.1 are deprecated aliases of the unqualified names and emit a `DeprecationWarning`.

### Additions
- Added an updated NeuroMechFly body, `rev2026`, and `NeuroMechFly(body_version=...)` to choose between it and the older body in the NeuroMechFly v2 paper, `"wangchen2023"`. `rev2026` has closed, repaired micro-CT meshes, legs pulled in to the scanned cuticle, eyes in their scanned seat, flattened wings rescaled to real flies' size, an abdomen girth measured in recordings, exactly symmetric midline parts, separate trochanter and femur segments, and front-knee and tarsal pivots moved to the joints' geometric centers. File path arguments of `NeuroMechFly` now default to the files of the selected body version. See the new page [NeuroMechFly body versions](body_versions.md).
- Added `KinematicPosePreset.NEUTRAL_FREE` and `KinematicPosePreset.NEUTRAL_TETHERED`, the standing poses of free and tethered flies, measured from tracked flies for the `rev2026` body. `KinematicPosePreset.NEUTRAL` still works on `rev2026` (its DoF names are renamed automatically).
- The `rev2026` body has claws and pulvilli from flybody ([Vaxenburg et al., 2025](https://doi.org/10.1038/s41586-025-09029-4)) on each `*_tarsus5` segment. They are visual only (no mass, no contacts) and are stored in the new `BaseFly.bodyseg_to_mjcfvisualgeom`; `colorize()` covers them.
- Added `NeuroMechFly(eye_map="zhao2025")`, a compound eye map with 857 ommatidia per eye placed along the optical axes measured by [Zhao et al. (2025)](https://doi.org/10.1038/s41586-025-09276-5), fitted to the `rev2026` eye. It is provided by the separate GPL-3.0 package `flygym-zhao2025-eyemap`, installed with the new optional dependency `pip install "flygym[zhao2025-eyemap]"`. The approach follows [#310](https://github.com/NeLy-EPFL/flygym/pull/310) (thanks @et22).
- Eye map files can contain a separate map for the right eye (`ommatidia_id_map_right`). The pooling and visualization methods of `Retina` take an `eye` argument. `Retina` also takes `vision_config_path` and `eye_map_path` instead of reading the `wangchen2023` files by hard-coded path; without them, it still uses the `wangchen2023` files, which match the eye cameras of `FlyBody` and the musculoskeletal fly.
- Added ray-traced vision, enabled with `NeuroMechFly.add_vision(render_method="raytrace")` (also for `FlyBody`). It casts rays from each ommatidium instead of averaging the pixels of one image per eye. `rays_per_ommatidia` and `ommatidia_fwhm` set the number of rays and the width of each ommatidium's receptive field. It requires the `warp` extra and is the most accurate with `eye_map="zhao2025"`. See the new tutorial _9. Vision_.
- `GPUSimulation` supports `get_ommatidia_readouts()` and `get_raw_vision()` for all parallel worlds with ray-traced vision.
- `convert_pose_axis_order()` takes a `fly_class` argument to convert poses of other fly models.
- `GPUSimulation` can now run the NoSlip solver, which MuJoCo Warp previously did not support. Pass `enable_noslip=True` to stop feet from slowly sliding on the ground, as in `Simulation`. It is disabled by default because it reduces throughput by about 45% with 1000 worlds.
- `Simulation` and `GPUSimulation` take an `integrator` argument. `integrator="discrete"` selects MuJoCo's new [`discrete` integrator](https://mujoco.readthedocs.io/en/stable/computation/index.html#geintegration), which stays accurate at larger timesteps, together with its faster NoSlip variant (`primalnoslip`). With NeuroMechFly walking on flat ground, a timestep of 0.2 ms instead of 0.1 ms is about 2× faster at similar accuracy, and 0.5 ms is about 4× faster at some loss of accuracy. It is slow with fluid forces: with `FlyBody(enable_fluid_forces=True)`, each step takes about 4× longer than with the default integrator. The default integrator is unchanged.
- The NeuroMechFly Live game shows an arrow pointing to the finish line ([#325](https://github.com/NeLy-EPFL/flygym/issues/325)).

### Changes
- `GPUSimulation.get_ommatidia_readouts()` and `GPUSimulation.get_raw_vision()` now raise a `NotImplementedError` with the default `render_method="camera"`. Previously, they silently used a CPU-side state that is not updated during GPU simulation.
- `Simulation` builds the retina from the vision config and eye map of the fly it simulates, and pools each eye's image with that eye's map. It raises an error if flies in the same simulation need different retinas.
- `download_all_assets()` also downloads the `rev2026` meshes.
- The locomotion examples in `flygym_demo.complex_terrain` (tutorials 4a–4d) and the GPU benchmark in `flygym_demo.benchmark` keep using the `wangchen2023` body, on which their preprogrammed steps, controller parameters and reference timings were obtained. `scripts/export_model_for_flexik.py` also keeps it. `make_locomotion_fly()` takes a `body_version` argument to use the other body. The interactive viewers (`scripts/launch_interactive_viewer.py` and the browser viewer), the NeuroMechFly Live game and the other tutorials use the `rev2026` body.
- The browser viewer and the NeuroMechFly Live game run MuJoCo 4.2.
- `MotionSnippet.get_joint_angles()` accepts the DoFs of either body version (the recording uses the fused trochanterfemur names).
- `FlyBody` no longer simulates the forces of the air (drag and lift) by default. They are negligible for walking, and skipping them speeds up the simulation by about 6%, or about 3× with `integrator="discrete"`. Pass `FlyBody(enable_fluid_forces=True)` to simulate them, for example for flight.
- `Simulation.reset()` and `GPUSimulation.reset()` now recompute derived quantities (body and camera poses, site positions, ...) from the reset state, like `forward()`. Previously, these were stale until the first step, so for example vision queried right after a reset rendered from wrong camera poses.
- `GPUSimulation.mjw_data` no longer has `xmat`, `geom_xmat` and `site_xmat`, which were removed in MuJoCo Warp 4. Code that reads them directly should use the quaternions `xquat`, `geom_xquat` and `site_xquat` (in w, x, y, z order) instead. `cam_xmat` and the CPU-side `Simulation.mj_data` are not affected.
- FlyGym now requires Pillow 13 (`pillow>=13,<14`), which fixes a series of vulnerabilities.

### Bug fixes
- Fixed `WarpGPUBatchRenderer` raising a `KeyError` when rendering only some of the cameras in the model, e.g. the tracking camera of a fly with vision.
- Fixed `get_bodysegment_contact_forces` ignoring all but the last geom of multi-geom segments (FlyBody, musculoskeletal) (#294, #331).
- Fixed FlyBody's air `density` and `viscosity` being left in cm units, which made the air 1000 times too dense and 10 times too viscous. FlyBody now falls and moves faster. This only matters with `enable_fluid_forces=True`.
- Fixed the fisheye correction of `Retina` folding pixels beyond its valid radius back onto mirrored copies of the raw image; these pixels are now out of bounds (black). With the `wangchen2023` eye cameras, all such pixels were already outside the raw image, so their outputs are unchanged.
- Fixed `scripts/dev/simplify_meshes.py` flattening interior vertices near the midplane when mirroring midline meshes; it now only snaps the seam vertices to the midplane.

### Housekeeping
- Bumped MuJoCo and MuJoCo Warp versions to 4.2. See the installation notes on [upgrading with `pip`](installation.md#upgrading-with-pip) and on [Intel Macs](installation.md#intel-macs).
- Switched the documentation site from ProperDocs and Material for MkDocs, which is reaching its end of life, to [Zensical](https://zensical.org/).
- Added `THIRD_PARTY_NOTICES.md`, which covers the material FlyGym includes from flybody and the separately licensed `zhao2025` eye map, and flybody's license file. Both files are included in the published packages.

### Contributors
@sibocw, @tkclam, @Jeevash23, @omnilink-tech, @et22, @TorgemanTarak

## Version 2.1.1 (2026–10–24)

### Additions
- Added `NeuroMechFlyWithSeparateTrochanterFemur`, a NeuroMechFly variant in which each leg's trochanter and femur are separate bodies (with separate meshes) rather than a single fused trochanterfemur body. This enables valid segmentation maps for these segments. We tentatively plan to make this the only supported NeuroMechFly body in FlyGym v3 ([#313](https://github.com/NeLy-EPFL/flygym/pull/313)).
- Added `GPUSimulation.set_state()`, `get_base_linear_velocity()`, and `get_base_angular_velocity()` ([#305](https://github.com/NeLy-EPFL/flygym/pull/305)).
- Added `forward()` to both `Simulation` and `GPUSimulation` to recompute derived quantities (e.g. body positions) without stepping physics.
- Lazy getters in `GPUSimulation` now accept an optional `dst` array to write into an existing buffer instead of allocating a new one ([#301](https://github.com/NeLy-EPFL/flygym/pull/301)).
- Added `World.fly` and `Simulation.fly` shorthands for single-fly setups, `Simulation.fly_lookup`, and `BaseFly.n_bodysegs`, `n_jointdofs`, and `get_n_actuated_jointdofs()` ([#301](https://github.com/NeLy-EPFL/flygym/pull/301)).
- Added `Retina.fisheye_image_to_hex_pxls()`, which fuses fisheye correction and ommatidia pooling into a single pass. CPU vision now uses it, making this step about 2× faster ([#308](https://github.com/NeLy-EPFL/flygym/pull/308), [#315](https://github.com/NeLy-EPFL/flygym/pull/315); thanks @Cr0me1ve).
- Added `scripts/export_model_for_flexik.py` to export the fly body plan for FlexIK.
- Added trajectory recording, which decouples the number of simulated worlds from the number of rendered ones. `Simulation.set_trajectory_recorder()` and `GPUSimulation.set_trajectory_recorder()` attach a recorder that stores only the kinematic state (`qpos` and mocap poses) at the video frame rate. The resulting `RecordedTrajectory` objects can be saved, sub-selected, and rendered to video afterwards with `flygym.recording.render_trajectories()` (CPU) or `flygym.warp.recording.render_trajectories_gpu()` (GPU batch rendering). A recorder can be used together with a renderer, and rendering a recorded trajectory gives exactly the same frames as rendering live. See the new tutorial _8. Recording and rendering trajectories_ ([#296](https://github.com/NeLy-EPFL/flygym/issues/296), [#319](https://github.com/NeLy-EPFL/flygym/pull/319)).

### Changes
- Renderers now draw a private copy of the simulation state in which body, camera, light, and tendon positions are recomputed from the current `qpos`. Previously, they drew the positions computed at the start of the last physics step, so frames lagged by one timestep. The simulation state itself is not modified ([#319](https://github.com/NeLy-EPFL/flygym/pull/319)).
- `WarpGPUBatchRenderer` now renders only the selected `worlds` instead of all simulated worlds, so rendering a few out of many worlds is much faster and uses less GPU memory ([#319](https://github.com/NeLy-EPFL/flygym/pull/319)).
- `GPUSimulation.reset()` now resets `mjw_data` in place using MuJoCo Warp's `reset_data_keyframe()`, instead of reallocating the GPU-side model and data on every reset ([#302](https://github.com/NeLy-EPFL/flygym/pull/302)). Note that, as with `Simulation.reset()`, derived kinematic quantities (`xpos`, `xquat`, …) are not recomputed on reset; call `forward()` if you need them.
- Remote assets are now stored as tarballs with SHA-256 checksums. FlyGym verifies the checksum after download and moves the extracted files into the cache atomically, which also makes concurrent downloads safe ([#303](https://github.com/NeLy-EPFL/flygym/pull/303)).
- `GPUSimulation` now uses a constraint solver tolerance of 1e-5 by default, configurable via the new `solver_tolerance` argument. Since MuJoCo Warp 3.10, which fixed a [float32 precision issue in its convergence check](https://github.com/google-deepmind/mujoco_warp/pull/1374), MuJoCo Warp's default tolerance (1e-6) causes a small fraction of worlds to stall until they hit the solver iteration limit, printing "solver iterations limit reached" warnings. Because all worlds wait for the slowest one, this slowed down GPU simulation by ~25% with 1000 worlds. With 1e-5, these stalls are essentially gone, while joint-angle tracking is unchanged within GPU run-to-run variability.
- `GPUSimulation` now disables MuJoCo Warp's solver and line search iteration limit warnings, which are printed once per world per step and could flood the output. This [follows MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground/commit/fb246cd). Warnings about contact and constraint buffer overflows are still shown.
- The WASM NeuroMechFly Live game is easier to play: stronger leg adhesion, faster turning, gamepad leg buttons matching the physical left/right layout, and correct colors for split trochanter/femur geoms ([#314](https://github.com/NeLy-EPFL/flygym/pull/314)).

### Bug fixes
- Fixed body-segment position/orientation getters returning wrong values when MuJoCo's `fusestatic` compiler option merges bodies and invalidates body IDs ([#312](https://github.com/NeLy-EPFL/flygym/pull/312)).
- Fixed the ground texture not showing in GPU batch rendering after the MuJoCo Warp 3.16 upgrade. MuJoCo Warp now maps textures on finite planes like the CPU renderer does, so FlyGym's workaround of scaling `texrepeat` down by 1000× was removed.
- Fixed `GPUSimulation` dropping the `timestep` override when GPU batch rendering is enabled, which recompiles the model.
- Fixed GPU benchmark and tutorial timings, which stopped the timer before queued GPU work finished and therefore overstated throughput by up to ~50% ([#311](https://github.com/NeLy-EPFL/flygym/pull/311); thanks @AdeliyaLeleytner).

### Housekeeping
- Bumped MuJoCo and MuJoCo Warp versions to 3.16.
- FlyGym now supports Python 3.12 – 3.15. The `rl` extra is not yet installable on Python 3.15 because PyTorch does not ship wheels for it.
- Updated Warp kernel type hints to the PEP 484-compliant `wp.array[dtype]` syntax and replaced string array dimensions with `TypeVar`s defined in `flygym.utils.typing` ([#304](https://github.com/NeLy-EPFL/flygym/pull/304)).
- Unit tests can now run in parallel via `pytest-xdist` (`pytest -n auto`).

### Contributors
@sibocw, @stimpfli, @AdeliyaLeleytner, @Cr0me1ve

## Version 2.1.0 (2026–06–24)

!!! danger "API-breaking changes"

    FlyGym 2.1.0 drops the `dm-control` PyMJCF backend in favour of MuJoCo's native `MjSpec` API
    ([#282](https://github.com/NeLy-EPFL/flygym/issues/282), [#285](https://github.com/NeLy-EPFL/flygym/pull/285)).
    Model elements (cameras, materials, bodies, joints, …) are now `mujoco._specs.Mjs*` objects rather than `dm_control.mjcf` wrappers. The following changes may require updates:

    - **`element.full_identifier` → `element.name`:** PyMJCF exposed `full_identifier` to return the fully-scoped compiled name (e.g. `"fly/trackcam"`). MjSpec mutates `.name` in place when a child spec is attached with a prefix, so `.name` already returns the prefixed name after `world.add_fly()`. Replace every occurrence of `.full_identifier` with `.name`.

        *Migration:* If you stored references to spec elements (e.g. the `MjsCamera` returned by `fly.add_tracking_camera()`) and later used `element.full_identifier` as a dict key or to look up the compiled ID, replace it with `element.name`:

        ```python
        # Before (PyMJCF)
        cam = fly.add_tracking_camera(name="body_cam")
        world.add_fly(fly, ...)
        frames = renderer.frames[cam.full_identifier]  # AttributeError under MjSpec

        # After (MjSpec)
        cam = fly.add_tracking_camera(name="body_cam")
        world.add_fly(fly, ...)
        frames = renderer.frames[cam.name]  # "fly_name/body_cam" after attachment
        ```

        No other change is needed: `cam.name` already returns the same prefixed string that `cam.full_identifier` used to return, because MjSpec mutates held element references in place when the child spec is attached.

    - **`spec.asset.find_all("material")` → `spec.materials`:** The PyMJCF tree-traversal helper is gone. MjSpec exposes typed collection properties (`spec.materials`, `spec.bodies`, `spec.joints`, etc.) directly on the `MjSpec` object.

    - **`add_tracking_camera` placement is now relative to the fly's root segment:** `Fly.add_tracking_camera()` now adds the camera *inside* the fly's root segment (thorax) body so that MuJoCo's `track` mode actually follows the fly as it moves. As a result, `pos_offset` (and `rotation`) are interpreted in the root segment's body frame rather than in world coordinates as before, and the default `pos_offset` changed from `(0, -7.5, 6)` to `(-0.5, -7.5, 5)`. The same `pos_offset` now yields the same camera position *relative to the fly* in every context (`FlatGroundWorld`, `TetheredWorld`, or a fly compiled on its own for `preview_model`).

        *Migration:* Any hard-coded `pos_offset` values must be re-tuned. A value that previously positioned the camera in the world frame now positions it relative to the root segment, which in the neutral pose sits roughly `(0.5, 0, 1.3)` mm from the fly's attachment point plus the spawn height. The camera will therefore appear higher and shifted toward the head unless you adjust the offset (to reproduce the old framing, subtract the root segment's rest position from your previous world-frame offset).

    - **`World.world_dof_neutral_states` is now a `set`, not a `dict`:** Under MjSpec, the neutral pose of world-level DoFs (e.g. the free joints by which flies are attached) is read from the compiled model's `qpos0` rest configuration. The explicit per-DoF state values that `World.world_dof_neutral_states` used to map to are therefore no longer needed, so the attribute is now a `set[str]` of DoF (joint) names rather than a `dict[str, list[float]]`. Relatedly, `World._attach_fly_mjcf` now returns a `set[str]` of the DoF names it created instead of a name → state mapping.

        *Migration:* If you read this attribute, iterate it as a set of names (iterating a `dict` already yielded its keys, so plain `for name in world.world_dof_neutral_states` is unaffected); subscripting it (`world.world_dof_neutral_states[name]`) no longer works. If you implement a custom `World` subclass, return a `set[str]` from `_attach_fly_mjcf`.

### Additions
- [Experimental feature] Integrated **FlyMimic** (Özdil et al., 2026): an imitation-learning task and a muscle-actuated musculoskeletal fly model ([#270](https://github.com/NeLy-EPFL/flygym/pull/270)). A tutorial is also added.
- [Experimental feature] Integrated the **FlyBody** model ([#272](https://github.com/NeLy-EPFL/flygym/pull/272)). Two tutorials are also added.
- Added an in-browser interactive viewer using WebAssembly ([#273](https://github.com/NeLy-EPFL/flygym/pull/273)).
- Moved the NeuroMechFly Live game into FlyGym and reimplemented it to run in-browser using WebAssembly ([#277](https://github.com/NeLy-EPFL/flygym/issues/277), [#278](https://github.com/NeLy-EPFL/flygym/pull/278)).
- Added standalone kinematic-replay scripts for end-to-end testing and profiling ([#283](https://github.com/NeLy-EPFL/flygym/issues/283)). A tutorial on profiling is also added.
- Added Docker installation instructions.
- Tutorial are now runnable in Google Colab ([#284](https://github.com/NeLy-EPFL/flygym/issues/284)).
- Bumped MuJoCo and MuJoCo Warp versions to 3.9 ([#281](https://github.com/NeLy-EPFL/flygym/issues/281), [#291](https://github.com/NeLy-EPFL/flygym/issues/291)).
- FlyGym now supports Python 3.12 – 3.14.
- Moved large asset files to an S3 bucket and made FlyGym download them lazily ([#280](https://github.com/NeLy-EPFL/flygym/issues/280), [#292](https://github.com/NeLy-EPFL/flygym/issues/292)).
- Added unit tests that execute the tutorial notebooks and check for errors ([#286](https://github.com/NeLy-EPFL/flygym/issues/286)).

### Bug fixes
- Fixed geom fitting that forced claw (tarsus5) geoms to capsules even when `UNMODIFIED` ([#274](https://github.com/NeLy-EPFL/flygym/issues/274)).
- Fixed packaging so the `flygym` package's bundled assets (simplified meshes, poses, configs, and the musculoskeletal MJCF) are reliably shipped in the built wheel/sdist. They are now declared explicitly under `[tool.setuptools.package-data]` rather than relying on `include-package-data`, which silently included nothing on a clean build (no MANIFEST.in / setuptools-scm).

### Housekeeping
- Switch from MkDocs to [ProperDocs](https://properdocs.org/), a fork of MkDocs 1.x.x that will continue to support for plugins like Material for MkDocs (see [this note](https://github.com/orgs/ProperDocs/discussions/33)).
- Added packaging tests (`tests/core/test_packaging.py`) that build a wheel and assert every bundled asset is shipped (large lazily-downloaded meshes excluded), with `flygym_demo` assets checked separately.


## Version 2.0.2 (2026–05–21)

!!! danger "API-breaking changes"

    - **Adhesion control range**: `Fly.add_leg_adhesion()` and `Simulation.set_leg_adhesion_states()` now use a normalised `[0, 1]` control range (0 = fully released, 1 = full gain) instead of the previous `[1, 100]` range. Boolean `0`/`1` adhesion commands that previously fell outside the valid range will now work as expected.
    - **`get_ground_contact_info()` first return value**: renamed from `contact_active` to `contact_found` and now returns the raw MuJoCo contact-sensor `found` channel (a floating-point value) rather than a booleanized flag. Code that compared `contact_active == 1` should now check `contact_found > 0`.
    - **`ContactParams.get_solimp_tuple()`**: now returns a 5-element tuple (was 4). The previously missing `solver_impedance_min2max_width` field is now included as the third element (`[dmin, dmax, width, midpoint, power]`), matching MuJoCo's `solimp` specification. Any code that destructured or indexed the old 4-tuple needs to be updated.

### Bug fixes
- `ContactParams.get_solimp_tuple()` previously returned a 4-element tuple, causing MuJoCo to silently use a default value for the transition-width parameter. It now returns the correct 5-element tuple.

### Additions
- Added vision to CPU-based simulation. Addition of vision to GPU-based simulation will be deferred for now.
- Added `GappedTerrainWorld`, `BlocksTerrainWorld`, and `MixedTerrainWorld` to `flygym.compose`.
- Added `Simulation.get_bodysegment_contact_forces()` for querying ground-contact forces on arbitrary body segments.
- Added locomotion controller examples (`CPGController`, `RuleBasedController`, `HybridController`, `HybridTurningController`) in `flygym_demo.complex_terrain`. Added tutorials accordingly.

### Housekeeping
- Switched formatter from Black to Ruff


## Version 2.0.1 (2026–04–16)
### Bug fixes
- Include sample Spotlight data in shipped `flygym_demo` build ([#259](https://github.com/NeLy-EPFL/flygym/pull/259)).
- Fix dimension check for 3D rotations specified in `axisangle` format.
- Fix bugs with creating `AnatomicalJoint` and `JointDOF` objects from strings.

### Additions
- New API to add sites to fly model and read out their positions
- Additional tutorial: _1bis. Advanced model composition_

### Housekeeping
- Add changelog and correct info in LICENSE

### Contributors
@sibocw, @djsamseng

## Version 2.0.0 (2026–04–02)

!!! danger "Full rewrite — not backward-compatible"

    This version is a full rewrite of the codebase and it is not backward-compatible. See [this page](https://github.com/NeLy-EPFL/flygym/blob/v2.0.0/docs/migration.md) for more info.


## Version 1.2.1

* Improve vision readout computing time by avoiding redundant memory copies
* Bump NumPy version to 2.* and end official support for macOS 13

## Version 1.2.0

!!! danger "API-breaking changes"

    * Enhance camera logic. See the Camera API reference for details.
    * Use the [FlyVis package](https://github.com/TuragaLab/flyvis) as [published on PyPI](https://pypi.org/project/flyvis/). Users should now use ``flyvis`` instead of ``flyvision`` as module name.

### Other changes
* Add NeuroMechFly game for outreach (used at EPFL Scientastic! Days, etc.).
* Transition from ``setup.py`` to ``pyproject.toml``, specifically using [Poetry](https://python-poetry.org/) as the build backend. Users can now install FlyGym with the exact versions of dependencies used by the developers by running ``poetry install`` from the root directory. This will create a virtual environment with the correct dependencies as specified in the included ``poetry.lock`` file, which is version-tracked as a part of the FlyGym Github repository.
* Add [VS Code devcontainer](https://code.visualstudio.com/docs/devcontainers/containers) support.
* Remove support for Python 3.9.

## Version 1.1.0
* Added cardinal direction sensing (vectors describing +x, +y, +z of the fly) to the observation space.
* Removed legacy spawn orientation preprocessing: Previously, pi/2 was subtracted from the user-specified spawn orientation on the x-y plane. This was to make the behavior consistent with a legacy version of NeuroMechFly. This behavior is no longer desired; from this version onwards, the spawn orientation is used as is.
* Strictly fixed the required MuJoCo version to 3.2.3, and dm_control version to 1.0.23. This is to prevent API-breaking changes in future versions of these libraries from affecting FlyGym. FlyGym maintainers will periodically check for compatibility with newer versions of these libraries.
* Changed flip detection method: Previously, flips are reported when all legs reliably lose contact with the ground. Now, we simply check if the z component of the "up" cardinal vector is negative. Additionally, the ``detect_flip`` parameter of ``Fly`` is now deprecated; flips are always detect and reported.
* Allowed different sets of DoFs to be monitored vs. actuated. Previously, the two sets are always the same.
* From this version onwards, we will use [EffVer](https://jacobtomlinson.dev/effver/) as the versioning policy. The version number will communicate how much effort we expect a user will need to spend to adopt the new version. While we previously tried to adhere to the stricter [SemVer](https://semver.org/), we found that it was not effective because many core dependencies of FlyGym (e.g., MuJoCo, NumPy, and Python itself) do not use SemVer.

## Version 1.0.1
Fixed minor bugs related to the set of DoFs in the predefined poses, and to rendering at extremely high frequencies. Fixed outdated class names and links in the docs. In addition, contact sensor placements used by the hybrid turning controller are now added to the ``preprogrammed`` module.

## Version 1.0.0
In spring 2024, NeuroMechFly was used, for the second time, in a course titled [Controlling behavior in animals and robots](https://edu.epfl.ch/coursebook/en/controlling-behavior-in-animals-and-robots-BIOENG-456) at EPFL. At the same time, we revised the NeuroMechFly v2 manuscript. In these processes, we significantly improved the FlyGym package, added new functionalities, and incorporated changes as we received feedback from the students. These enhancements are released as FlyGym version 1.0.0. This release is not backward compatible; please refer to the [tutorials](https://neuromechfly.org/tutorials/index.html) and [API references](https://neuromechfly.org/api_ref/index.html) for more information. The main changes are:

!!! info "Major API changes"

    * The ``NeuroMechFly`` class is split into ``Fly``, a class that represents the fly, and ``Simulation``, a class that represents the simulation, which can potentially contain multiple flies.
    * The ``Parameters`` class is deprecated. Parameters related to the fly (such as joint parameters, actuated DoFs, etc.) should be set directly on the ``Fly`` object. Parameters related to the simulation (such as the time step, the render cameras, etc.) should be set directly on the ``Simulation`` object.
    * A new ``Camera`` class is introduced. A simulation can contain multiple cameras.

### New examples
See [examples](https://github.com/NeLy-EPFL/flygym/tree/main/flygym/examples):

* Path integration based on ascending mechanosensory feedback.
* Head stabilization based on ascending mechanosensory feedback.
* Navigating a complex plume, simulated separately in a fluid mechanics simulator.
* Following another fly using a realistic, connectome-constrained neural network that processes visual inputs.

## Version 0.2.5
Modify model file to make it compatible with MuJoCo 3.1.1. Disable Python 3.7 support accordingly.

## Version 0.2.4
Set MuJoCo version to 2.3.7. Documentation updates.

## Version 0.2.3
Various bug fixes. Improved placement of the spherical treadmill in the tethered environment.

## Version 0.2.2
Changed default joint kp and adhesion forces to those used in the controller comparison task. Various minor bug fixes. Documentation updates.

## Version 0.2.1
Simplified class names: ``NeuroMechFlyMuJoCo`` → ``NeuroMechFly``, ``MuJoCoParameters`` → ``Parameters``. Minor documentation updates.

## Version 0.2.0
The current base version — major API change from 0.1.x.

## Version 0.1.x
Versions used during the initial development of NeuroMechFly v2.

## Unversioned
Versions used for the Spring 2023 offering of BIOENG-456 Controlling Behavior in Animals and Robots course at EPFL.
