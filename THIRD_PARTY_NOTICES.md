# Third-party notices

FlyGym is licensed under the Apache License 2.0. This file lists the third-party material that FlyGym uses.

## flybody (shipped with FlyGym, modified)

- Source: https://github.com/TuragaLab/flybody (Vaxenburg et al., 2025, [doi:10.1038/s41586-025-09029-4](https://doi.org/10.1038/s41586-025-09029-4))
- License: Apache License 2.0, included at [`licenses/flybody-LICENSE.txt`](licenses/flybody-LICENSE.txt)
- Used in:
  - The `FlyBody` model (`src/flygym/assets/model/flybody/` and its separately downloaded meshes). The model definition was converted to FlyGym's configuration files, naming and units.
  - The claws and pulvilli of the NeuroMechFly `rev2026` body (`*_claws.stl` and `*_pulvilli.stl`). They were cut from flybody's claw meshes, scaled, repositioned and simplified.

## Zhao et al. (2025) eye map (not shipped with FlyGym)

The optional compound eye map `NeuroMechFly(eye_map="zhao2025")` comes from a different project with a different license. It is derived from the ommatidia measurements of Zhao et al., which are released under the GNU General Public License v3.0 (GPL-3.0). We therefore host and distribute it separately from FlyGym, as the package `flygym-zhao2025-eyemap`, also under GPL-3.0. FlyGym contains none of these data and does not install the package by default; `pip install "flygym[zhao2025-eyemap]"` does.

- Original data: https://github.com/reiserlab/eyemap_T4 (Zhao et al., 2025, [doi:10.1038/s41586-025-09276-5](https://doi.org/10.1038/s41586-025-09276-5))
- Eye map package: https://github.com/NeLy-EPFL/flygym-zhao2025-eyemap
- License: GPL-3.0, see the `LICENSE` file in the eye map package's repository
