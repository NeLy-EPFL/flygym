# Browser (WebAssembly) apps

In-browser apps that run the **NeuroMechFly** model with [MuJoCo compiled to
WebAssembly](https://github.com/google-deepmind/mujoco) and render it with
[Three.js](https://threejs.org/) — no Python, no install. Two apps share one
vendor bundle and one helper module:

```
wasm/
  shared/
    scene.js           MuJoCo load + FS write + mesh build + per-frame geom sync
    vendor/            (gitignored) MuJoCo-WASM (mujoco.js/.wasm) + Three.js
  viewer/              interactive posing viewer (counterpart of the native viewer)
    viewer.html, viewer.js
    assets/            (gitignored, generated) flat-ground fly MJCF + meshes + meta
  game/                the NeuroMechFly Live slalom game
    game.html, game.js
    assets/            (gitignored, generated) slalom-arena MJCF + meshes + meta
                       + baked CPG / preprogrammed-step tables
```

- **Viewer** — see [`viewer/README.md`](viewer/README.md). Pose the fly with one
  slider per leg actuator; toggle contact/force/joint/actuator overlays.
- **Game** — see [`game/README.md`](game/README.md). Pilot the fly through a
  slalom track to a finish line at three levels of neural abstraction (CPG /
  tripod gait / individual legs).

## How it's wired into the docs

`docs/wasm` is a symlink to this directory, so Zensical copies the apps into the built site and reloads them when they change during `zensical serve`. Pages embed them with paths relative to `docs/`, such as `wasm/viewer/viewer.html`.

The heavy files are kept out of git. Fetch or build them once before serving the site:

```sh
uv run python scripts/dev/prepare_wasm.py                # vendor files + assets
uv run python scripts/dev/prepare_wasm.py --vendor-only
```

This downloads `shared/vendor/` (`@mujoco/mujoco@4.2.0` and `three@0.169.0` from npm) and builds any missing `assets/` from the live flygym model, using `scripts/dev/build_wasm_viewer_assets.py` and `scripts/dev/build_wasm_game_assets.py`.

## Deploying

[`scripts/dev/push_doc_site.sh`](../scripts/dev/push_doc_site.sh) `VERSION` is the single entry point: it ensures `shared/vendor/` is present, offers to regenerate the viewer + game `assets/`, then builds the site with `mike` (which bundles `wasm/` into it) and pushes it to the `VERSION/` directory on the `gh-pages` branch of [`NeLy-EPFL/flygym-docs`](https://github.com/NeLy-EPFL/flygym-docs). The heavy vendor + generated assets therefore never bloat this repo.

## Attribution

- **Models** (`*/assets/model/`): the NeuroMechFly v2 biomechanical model,
  generated from [flygym](https://github.com/NeLy-EPFL/flygym) (Apache-2.0).
  Please cite the NeuroMechFly v2 publication (see https://neuromechfly.org/).
- **`shared/vendor/mujoco/`**: [MuJoCo](https://github.com/google-deepmind/mujoco)
  by Google DeepMind, compiled to WebAssembly (Apache-2.0).
- **`shared/vendor/three/`**: [Three.js](https://threejs.org/) (MIT).
