import warnings
from dataclasses import dataclass, replace
from os import PathLike
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from flygym import assets_dir
from flygym.anatomy import (
    BodySegment,
    LEGS,
    LEG_LINKS,
    LEG_LINKS_FUSED_TROCHANTERFEMUR,
    ALL_SEGMENT_NAMES,
    ALL_SEGMENT_NAMES_FUSED_TROCHANTERFEMUR,
    ContactBodiesPreset,
    FusedTrochanterFemurContactBodiesPreset,
    JointPreset,
    FusedTrochanterFemurJointPreset,
    separate_trochanterfemur_in_dof_name,
)
from flygym.compose.fly.base_fly import BaseFly, MeshType, GeomFittingOption
from flygym.compose.pose import KinematicPose, KinematicPosePreset
from flygym.utils.assets_lazy_loading import lazy_load_asset_dir
from flygym.utils.mjcf import GEOM_TYPES

__all__ = [
    "NeuroMechFly",
    "NeuroMechFlyWithSeparateTrochanterFemur",
    "Fly",
    "BodyVersion",
    "DEFAULT_BODY_VERSION",
    "EyeMap",
]


# Fullsize mesh sets, relative to the flygym_assets/ dir on the S3 bucket and the
# local cache dir
NEUROMECHFLY_FULLSIZE_MESH_DIR = "neuromechfly_fullsize_meshes_20261021a"
NEUROMECHFLY_REV2026_FULLSIZE_MESH_DIR = (
    "neuromechfly_rev2026_fullsize_meshes_20261130a"
)

BodyVersion = Literal["wangchen2023", "rev2026"]
DEFAULT_BODY_VERSION: BodyVersion = "rev2026"

EyeMap = Literal["hexagonal", "zhao2025"]

# Visual-only parts attached to each `{leg}_tarsus5` body if the mesh folder of the
# body version has a `{leg}_{part}.stl` file
TARSUS5_VISUAL_PARTS = ("claws", "pulvilli")


@dataclass(frozen=True)
class BodyVersionSpec:
    """Files and settings of one NeuroMechFly body version.

    Attributes:
        model_dir: Folder with the bundled files of the version (rigging, MuJoCo
            globals, visuals, vision config, compound eye map, poses, and simplified
            meshes).
        fullsize_mesh_dir: Name of the fullsize mesh set on S3 (see
            `flygym.utils.assets_lazy_loading.lazy_load_asset_dir`).
        separate_trochanterfemur: If True, the trochanter and the femur are separate
            body segments. Otherwise, they are fused into a `trochanterfemur` segment.
        rigging_filename: Name of the rigging config file in `model_dir`.
    """

    model_dir: Path
    fullsize_mesh_dir: str
    separate_trochanterfemur: bool
    rigging_filename: str = "rigging.yaml"

    @property
    def rigging_config_path(self) -> Path:
        return self.model_dir / self.rigging_filename

    @property
    def mesh_basedir(self) -> Path:
        return self.model_dir / "meshes"

    @property
    def mujoco_globals_path(self) -> Path:
        return self.model_dir / "mujoco_globals.yaml"

    @property
    def visuals_config_path(self) -> Path:
        return self.model_dir / "visuals.yaml"

    @property
    def vision_config_path(self) -> Path:
        return self.model_dir / "vision.yaml"

    @property
    def eye_map_path(self) -> Path:
        return self.model_dir / "compound_eye.npz"


BODY_VERSIONS: dict[str, BodyVersionSpec] = {
    "wangchen2023": BodyVersionSpec(
        model_dir=assets_dir / "model/neuromechfly",
        fullsize_mesh_dir=NEUROMECHFLY_FULLSIZE_MESH_DIR,
        separate_trochanterfemur=False,
    ),
    "rev2026": BodyVersionSpec(
        model_dir=assets_dir / "model/neuromechfly_rev2026",
        fullsize_mesh_dir=NEUROMECHFLY_REV2026_FULLSIZE_MESH_DIR,
        separate_trochanterfemur=True,
    ),
}

# Pose presets fitted on the rev2026 rig, with separate trochanter and femur DoFs
_REV2026_POSE_PRESETS = (
    KinematicPosePreset.NEUTRAL_FREE,
    KinematicPosePreset.NEUTRAL_TETHERED,
)


class NeuroMechFly(BaseFly):
    """The NeuroMechFly body model for *Drosophila melanogaster*.

    NeuroMechFly is derived from a micro-CT scan of a real fly. It is the
    default body model in FlyGym and supports all locomotion, sensorimotor,
    and vision experiments. For an alternative anatomically detailed model
    with wing and abdomen degrees of freedom, see `FlyBody`.

    Both `NeuroMechFly` and `FlyBody` inherit from `BaseFly` and expose the
    same composition API, so they can be used interchangeably.

    Each leg consists of a coxa, trochanter, femur, tibia, and five tarsal segments
    (e.g. `lf_coxa`, `lf_trochanter`, ... for the left front leg). By default, there is
    no joint between the trochanter and the femur. Use `JointPreset` to choose the
    joints and `ContactBodiesPreset` to choose the segments that can touch the ground.
    The claws and pulvilli at the leg tips are visual only (see
    `bodyseg_to_mjcfvisualgeom`).

    Two neutral poses are available: `KinematicPosePreset.NEUTRAL_FREE` for a freely
    standing or walking fly, and `KinematicPosePreset.NEUTRAL_TETHERED` for a tethered
    fly.

    When the MuJoCo compiler parameter `fusestatic` is true, the trochanter and the
    femur are fused at compile time if there is no joint between them.

    !!! info "Using the older NeuroMechFly v2 body"

        Everything above describes the default body, `body_version="rev2026"`. The
        body of NeuroMechFly v2 (Wang-Chen et al., 2024) remains available as
        `body_version="wangchen2023"`. The main differences in usage are:

        - Each leg has a single fused `trochanterfemur` segment. Use
          `FusedTrochanterFemurJointPreset` and
          `FusedTrochanterFemurContactBodiesPreset` instead of the presets above.
        - Its only neutral pose is `KinematicPosePreset.NEUTRAL`.
        - It has no claws or pulvilli.

        Poses made for the older body, such as `KinematicPosePreset.NEUTRAL`, can also
        be used on the default body. Their DoF names are converted automatically: the
        coxa-trochanterfemur joint becomes the coxa-trochanter joint, and the
        trochanterfemur-tibia joint becomes the femur-tibia joint (see
        `flygym.anatomy.separate_trochanterfemur_in_dof_name`).

    Args:
        name: Identifier for this fly instance. Defaults to `"nmf"`.
        body_version: Version of the body, `"rev2026"` or `"wangchen2023"`. It sets
            the defaults of all file paths below, the body segments and the
            matching preset classes.
        rigging_config_path: Path to YAML file defining body segment positions,
            orientations, and masses. Defaults to the one of `body_version`.
        mesh_basedir: Directory containing STL mesh files for body segments, in one
            subdirectory per `MeshType`. Defaults to the one of `body_version`.
            Ignored for `MeshType.FULLSIZE`, whose meshes are downloaded from S3.
        mujoco_globals_path: Path to YAML file with global MuJoCo parameters.
            Defaults to the one of `body_version`.
        root_segment: Root body segment for the kinematic tree.
        mirror_left2right: If True, mirror left-side meshes for the right side.
        mesh_type: Mesh resolution to use.
        geom_fitting_option: How to fit collision geometries.
        vision_config_path: Path to YAML file with vision sensor configuration.
            Defaults to the one of `body_version`.
        eye_map: Compound eye map used to simulate the retina (see
            `flygym.vision.retina.Retina`):

            - `"hexagonal"` (default): a regular hexagonal lattice of ommatidia
              covering the image of each eye camera (721 ommatidia per eye with the
              default vision config of either body version), bundled with flygym.
            - `"zhao2025"`: 857 ommatidia per eye, placed along the optical axes
              that Zhao et al. (2025) measured in a real fly's eye. Only available
              for `body_version="rev2026"`, whose eye mesh and eye cameras it was
              built for. It is provided by the optional package
              `flygym-zhao2025-eyemap` (GPL-3.0), installed with
              `pip install "flygym[zhao2025-eyemap]"`.

    Attributes:
        body_version: Version of the body.
        eye_map: Compound eye map used to simulate the retina.
        eye_map_path: Path to the compound eye map (`.npz` file with
            `ommatidia_id_map` and `pale_mask`) used to simulate the retina.
        LEG_LINKS: Leg segment links from proximal to distal (depends on
            `body_version`).
        CONTACT_BODIES_PRESET_CLASS: Contact bodies preset enum matching the body
            segments of this fly (depends on `body_version`).
    """

    # Available body versions. Overridden by subclasses that support fewer versions.
    _BODY_VERSIONS: dict[str, BodyVersionSpec] = BODY_VERSIONS

    def __init__(
        self,
        name: str = "nmf",
        *,
        body_version: BodyVersion = DEFAULT_BODY_VERSION,
        rigging_config_path: PathLike | None = None,
        mesh_basedir: PathLike | None = None,
        mujoco_globals_path: PathLike | None = None,
        root_segment: BodySegment | str = "c_thorax",
        mirror_left2right: bool = True,
        mesh_type: MeshType = MeshType.SIMPLIFIED_MAX2000FACES,
        geom_fitting_option: GeomFittingOption = GeomFittingOption.UNMODIFIED,
        vision_config_path: PathLike | None = None,
        eye_map: EyeMap = "hexagonal",
    ) -> None:
        if body_version not in self._BODY_VERSIONS:
            raise ValueError(
                f"Invalid body_version {body_version!r} for {type(self).__name__}. "
                f"Must be one of {list(self._BODY_VERSIONS)}."
            )
        self.body_version = body_version
        self._spec = spec = self._BODY_VERSIONS[body_version]
        vision_config_path = vision_config_path or spec.vision_config_path
        self.eye_map = eye_map
        if eye_map == "hexagonal":
            self.eye_map_path = spec.eye_map_path
        elif eye_map == "zhao2025":
            if body_version != "rev2026":
                raise ValueError(
                    "eye_map='zhao2025' is built for body_version='rev2026', but "
                    f"this fly has body_version={body_version!r}."
                )
            self.eye_map_path = _get_zhao2025_eye_map_path(vision_config_path)
        else:
            raise ValueError(
                f"Invalid eye_map {eye_map!r}. Must be 'hexagonal' or 'zhao2025'."
            )

        # Set the anatomy before building the body. These are class attributes in
        # other fly models, but depend on the body version here.
        if spec.separate_trochanterfemur:
            self.LEG_LINKS = LEG_LINKS
            self.CONTACT_BODIES_PRESET_CLASS = ContactBodiesPreset
        else:
            self.LEG_LINKS = LEG_LINKS_FUSED_TROCHANTERFEMUR
            self.CONTACT_BODIES_PRESET_CLASS = FusedTrochanterFemurContactBodiesPreset

        super().__init__(
            name=name,
            rigging_config_path=rigging_config_path or spec.rigging_config_path,
            mesh_basedir=mesh_basedir or spec.mesh_basedir,
            mujoco_globals_path=mujoco_globals_path or spec.mujoco_globals_path,
            root_segment=root_segment,
            mirror_left2right=mirror_left2right,
            mesh_type=mesh_type,
            geom_fitting_option=geom_fitting_option,
            vision_config_path=vision_config_path,
        )
        self._add_tarsus5_visual_geoms()

    def get_pose_lookup(
        self, neutral_pose: KinematicPose | KinematicPosePreset | None
    ) -> dict[str, float]:
        """Same as `BaseFly.get_pose_lookup`. If the trochanter and the femur are
        separate, DoF names of the fused trochanterfemur are renamed to their
        equivalents in this model.

        Raises:
            ValueError: If `neutral_pose` is a preset made for another body version.
        """
        if neutral_pose in _REV2026_POSE_PRESETS and self.body_version != "rev2026":
            raise ValueError(
                f"{neutral_pose} is made for body_version='rev2026', but this fly "
                f"has body_version={self.body_version!r}. Use "
                "KinematicPosePreset.NEUTRAL instead."
            )
        lookup = super().get_pose_lookup(neutral_pose)
        if self._spec.separate_trochanterfemur:
            lookup = {
                separate_trochanterfemur_in_dof_name(k): v for k, v in lookup.items()
            }
        return lookup

    def colorize(self, visuals_config_path: PathLike | None = None) -> None:
        """Apply colors and textures to the NeuroMechFly model.

        Args:
            visuals_config_path: Path to the YAML file defining per-segment material
                and texture assignments. Defaults to the one of the body version.
        """
        super().colorize(visuals_config_path or self._spec.visuals_config_path)

    def _all_possible_joint_preset(self):
        if self._spec.separate_trochanterfemur:
            return JointPreset.ALL_POSSIBLE
        return FusedTrochanterFemurJointPreset.ALL_POSSIBLE

    def _add_mesh_assets(
        self, mesh_basedir: PathLike, mirror_left2right: bool, mesh_type: MeshType
    ) -> None:
        # Simplified meshes are bundled with the package; fullsize meshes are
        # downloaded from S3 and cached on first use.
        if mesh_type == MeshType.FULLSIZE:
            mesh_dir = lazy_load_asset_dir(self._spec.fullsize_mesh_dir)
        else:
            mesh_dir = Path(mesh_basedir) / mesh_type.value

        if self._spec.separate_trochanterfemur:
            segment_names = ALL_SEGMENT_NAMES
        else:
            segment_names = ALL_SEGMENT_NAMES_FUSED_TROCHANTERFEMUR
        for segment_name in segment_names:
            mesh_path, y_sign = _get_mesh_file(
                mesh_dir, segment_name, mirror_left2right
            )
            if not mesh_path.exists():
                raise FileNotFoundError(
                    f"Mesh file not found for segment {segment_name}: {mesh_path}"
                )
            self._add_mesh_asset(segment_name, mesh_path, y_sign)

        # Optional visual-only parts on tarsus5 (e.g. claws), named after the part
        for leg in LEGS:
            for part in TARSUS5_VISUAL_PARTS:
                mesh_name = f"{leg}_{part}"
                mesh_path, y_sign = _get_mesh_file(
                    mesh_dir, mesh_name, mirror_left2right
                )
                if mesh_path.exists():
                    self._add_mesh_asset(mesh_name, mesh_path, y_sign)

    def _add_mesh_asset(self, mesh_name: str, mesh_path: Path, y_sign: int) -> None:
        self.bodyseg_to_mjcfmesh[mesh_name] = self.mjcf_root.add_mesh(
            name=mesh_name,
            file=str(mesh_path),
            scale=(self.SCALE, y_sign * self.SCALE, self.SCALE),
        )

    def _add_tarsus5_visual_geoms(self) -> None:
        """Add a visual-only geom (no contacts, no mass) on `{leg}_tarsus5` for each
        tarsus5 visual part with a mesh. Contacts and adhesion stay on the tarsus5
        geom itself."""
        for leg in LEGS:
            tarsus5 = BodySegment(f"{leg}_tarsus5")
            tarsus5_geom = self.bodyseg_to_mjcfgeom[tarsus5][0]
            for part in TARSUS5_VISUAL_PARTS:
                part_name = f"{leg}_{part}"
                if part_name not in self.bodyseg_to_mjcfmesh:
                    continue
                geom = self.bodyseg_to_mjcfbody[tarsus5].add_geom(
                    name=part_name,
                    type=GEOM_TYPES["mesh"],
                    meshname=part_name,
                    mass=0,
                    contype=0,
                    conaffinity=0,
                    group=tarsus5_geom.group,
                )
                self.bodyseg_to_mjcfvisualgeom.setdefault(tarsus5, []).append(geom)


class NeuroMechFlyWithSeparateTrochanterFemur(NeuroMechFly):
    """The `"wangchen2023"` NeuroMechFly body with the trochanter and the femur as
    separate body segments.

    In the `"wangchen2023"` body, the trochanter and the femur form a single
    `trochanterfemur` segment. Here, they are separate segments (e.g. `lf_trochanter`
    and `lf_femur`), as in the `"rev2026"` body, so that each has its own body and
    geom (e.g. for segmentation maps). Use `JointPreset` and `ContactBodiesPreset`
    with this model, not their `FusedTrochanterFemur*` variants.

    The two are often considered to be fused in real flies (at least in Lobato-Rios et
    al., 2022), so biological joint presets add no DoF between them and the kinematics
    are the same as in the fused body. The physics is close but not bit-for-bit
    identical, because the mass distribution of the two segments is derived from
    separate meshes. Joint DoFs of the fused anatomy are renamed as in the
    `"rev2026"` body (see `NeuroMechFly`).

    To use separate trochanter and femur segments with the current body, use
    `NeuroMechFly(body_version="rev2026")` (the default) instead.

    Args:
        name: Same as `NeuroMechFly`.
        **kwargs: Same as `NeuroMechFly`, except `body_version`, which is always
            `"wangchen2023"`.
    """

    _BODY_VERSIONS = {
        "wangchen2023": replace(
            BODY_VERSIONS["wangchen2023"],
            separate_trochanterfemur=True,
            rigging_filename="rigging_separate_trochanterfemur.yaml",
        )
    }

    def __init__(self, name: str = "nmf", **kwargs: Any) -> None:
        super().__init__(name, body_version="wangchen2023", **kwargs)


def _get_mesh_file(
    mesh_dir: Path, mesh_name: str, mirror_left2right: bool
) -> tuple[Path, int]:
    """Return the mesh file of a body segment or visual part, and the sign to apply
    to its y axis. With `mirror_left2right`, right-side meshes are the left ones
    mirrored across the xz plane."""
    if mirror_left2right and mesh_name[0] == "r":
        return (mesh_dir / f"l{mesh_name[1:]}.stl").resolve(), -1
    return (mesh_dir / f"{mesh_name}.stl").resolve(), 1


def _get_zhao2025_eye_map_path(vision_config_path: PathLike) -> Path:
    """Return the path of the Zhao et al. 2025 eye map from the optional package
    `flygym-zhao2025-eyemap`, after checking that it was built for the eye camera
    settings in `vision_config_path`.

    Raises:
        ImportError: If `flygym-zhao2025-eyemap` is not installed.
        ValueError: If the eye map was built for other camera settings.
    """
    try:
        import flygym_zhao2025_eyemap
    except ImportError as e:
        raise ImportError(
            "eye_map='zhao2025' requires the optional package "
            "flygym-zhao2025-eyemap (licensed under GPL-3.0). Install it with "
            '`pip install "flygym[zhao2025-eyemap]"`.'
        ) from e

    with open(vision_config_path) as f:
        vision_config = yaml.safe_load(f)
    expected = {
        key: vision_config[key]
        for key in (
            "fovy_per_eye",
            "raw_img_height_px",
            "raw_img_width_px",
            "fisheye_zoom",
            "fisheye_distortion_coefficient",
        )
    }
    sensors = vision_config["sensors"]
    for eye in ("l_eye", "r_eye"):
        expected[f"{eye}/camera_orientation"] = sensors[f"{eye}_cam"]["orientation"]

    eye_map_path = flygym_zhao2025_eyemap.EYE_MAP_PATH
    with np.load(eye_map_path) as eye_map:
        mismatches = [
            f"{key}: {eye_map[key].tolist()} (eye map) vs. {value} (vision config)"
            for key, value in expected.items()
            if not np.allclose(eye_map[key], value)
        ]
    if mismatches:
        raise ValueError(
            "The Zhao et al. 2025 eye map was built for other eye camera settings "
            f"than those in {vision_config_path}:\n  " + "\n  ".join(mismatches)
        )
    return eye_map_path


class Fly(NeuroMechFly):
    """Deprecated alias for `NeuroMechFly`. Will be removed in a future release."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        warnings.warn(
            "`Fly` is deprecated and will be removed in a future release; "
            "use `NeuroMechFly` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)
