"""Convert manually specified poses to all axis orders.

Reads every `<pose_dir>/_manual_specs/<pose_name>.yaml`, copies it to
`<pose_dir>/<pose_name>/<its axis order>.yaml`, and writes the same pose converted
to each other axis order (fitted by inverse kinematics, see
`flygym.utils.pose_conversion.convert_pose_axis_order`) next to it. Only left-side
and midline angles are written; flygym mirrors the left side to the right.

Usage:
    # wangchen2023 (default)
    python scripts/dev/convert_pose_to_all_axis_orders.py

    # rev2026
    python scripts/dev/convert_pose_to_all_axis_orders.py --pose-dir src/flygym/assets/model/neuromechfly_rev2026/pose --rigging-config-path src/flygym/assets/model/neuromechfly_rev2026/rigging.yaml --mesh-basedir src/flygym/assets/model/neuromechfly_rev2026/meshes --separate-trochanterfemur --decimals 1 --no-viewer
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import yaml
from loguru import logger

from flygym import assets_dir
from flygym.anatomy import (
    Skeleton,
    ActuatedDOFPreset,
    BaseJointPreset,
    JointPreset,
    SeparateTrochanterFemurJointPreset,
    JointDOF,
    AxisOrder,
)
from flygym.compose import (
    ActuatorType,
    BaseFly,
    FlatGroundWorld,
    KinematicPose,
    NeuroMechFly,
    NeuroMechFlyWithSeparateTrochanterFemur,
)
from flygym.rendering import launch_interactive_viewer
from flygym.utils.math import Rotation3D
from flygym.utils.pose_conversion import convert_pose_axis_order, get_xpos0_xquat0

actuated_dofs = ActuatedDOFPreset.LEGS_ACTIVE_ONLY
actuator_type = ActuatorType.POSITION
actuator_position_gain = 50.0
spawn_position = (0, 0, 0.8)  # xyz in mm
spawn_rotation = Rotation3D("quat", (1, 0, 0, 0))  # wxyz in quaternion


def launch_viewer(
    neutral_pose: KinematicPose,
    fly_class: type[BaseFly],
    fly_kwargs: dict,
    joint_preset: BaseJointPreset,
):
    fly = fly_class(**fly_kwargs)

    skeleton = Skeleton(joint_preset=joint_preset, axis_order=neutral_pose.axis_order)
    fly.add_joints(skeleton, neutral_pose)

    actuated_dofs_list = skeleton.get_actuated_dofs_from_preset(actuated_dofs)
    fly.add_actuators(
        actuated_dofs_list,
        actuator_type,
        neutral_input=neutral_pose,
        kp=actuator_position_gain,
        ctrlrange=(-3.14, 3.14),
    )

    fly.colorize()
    fly.add_tracking_camera(name="trackingcam")

    world = FlatGroundWorld()
    contact_bodies = fly.CONTACT_BODIES_PRESET_CLASS.LEGS_THORAX_ABDOMEN_HEAD
    world.add_fly(
        fly,
        spawn_position,
        spawn_rotation,
        bodysegs_with_ground_contact=contact_bodies,
    )

    # Compile model and get data container
    mj_model, mj_data = world.compile()

    # Launch interactive viewer
    launch_interactive_viewer(mj_model, mj_data)


def get_body_poses(
    pose: KinematicPose,
    fly_class: type[BaseFly],
    fly_kwargs: dict,
    joint_preset: BaseJointPreset,
) -> tuple[np.ndarray, np.ndarray]:
    """Return global body positions and quaternions of a fly in the given pose."""
    fly = fly_class(**fly_kwargs)
    fly.add_joints(
        Skeleton(axis_order=pose.axis_order, joint_preset=joint_preset), pose
    )
    mj_model, mj_data = fly.compile()
    return get_xpos0_xquat0(mj_model, mj_data)


def log_residuals(
    pose: KinematicPose,
    ref_pose: KinematicPose,
    fly_class: type[BaseFly],
    fly_kwargs: dict,
    joint_preset: BaseJointPreset,
) -> None:
    """Log the largest body position and orientation differences between poses."""
    xpos, xquat = get_body_poses(pose, fly_class, fly_kwargs, joint_preset)
    ref_xpos, ref_xquat = get_body_poses(ref_pose, fly_class, fly_kwargs, joint_preset)
    pos_err_um = np.linalg.norm(xpos - ref_xpos, axis=1) * 1000
    cos_half_angle = np.clip(np.abs(np.sum(xquat * ref_xquat, axis=1)), 0, 1)
    rot_err_deg = np.rad2deg(2 * np.arccos(cos_half_angle))
    logger.info(
        f"{pose.axis_order.to_str()}: body position error max "
        f"{pos_err_um.max():.1f} um (median {np.median(pos_err_um):.1f} um), "
        f"orientation error max {rot_err_deg.max():.2f} deg "
        f"(median {np.median(rot_err_deg):.2f} deg)"
    )


def write_pose_yaml(pose: KinematicPose, output_path: Path, decimals: int = 0):
    # Sort joint angles by joint name for consistency
    joint_angles_rad_dict = dict(sorted(pose.joint_angles_lookup_rad.items()))

    # Remove all joints on the right side since they can be mirrored from the left side
    joint_angles_rad_dict = {
        k: v
        for k, v in joint_angles_rad_dict.items()
        if JointDOF.from_name(k).child.pos[0] != "r"
    }

    # Convert to degrees for better readability in YAML file
    # Also round to the given number of decimals and remove zeros
    joint_angles_deg_dict = {
        k: round(float(np.rad2deg(v)), decimals or None)
        for k, v in joint_angles_rad_dict.items()
    }
    joint_angles_deg_dict = {k: v for k, v in joint_angles_deg_dict.items() if v != 0}

    output_data = {
        "angle_unit": "degree",
        "axis_order": pose.axis_order.to_list_of_str(),
        "joint_angles": joint_angles_deg_dict,
    }

    with open(output_path, "w") as f:
        yaml.dump(output_data, f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--pose-dir",
        type=Path,
        default=assets_dir / "model/neuromechfly/pose",
        help="Folder with the `_manual_specs/` subfolder; outputs are written here.",
    )
    parser.add_argument(
        "--rigging-config-path",
        type=Path,
        default=None,
        help="Rigging config of the fly model. Defaults to the model's default.",
    )
    parser.add_argument(
        "--mesh-basedir",
        type=Path,
        default=None,
        help="Mesh folder of the fly model. Defaults to the model's default.",
    )
    parser.add_argument(
        "--separate-trochanterfemur",
        action="store_true",
        help="Use `NeuroMechFlyWithSeparateTrochanterFemur` instead of `NeuroMechFly`.",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=0,
        help="Decimals of the written angles (in degrees).",
    )
    parser.add_argument(
        "--no-viewer",
        action="store_true",
        help="Do not open an interactive viewer for each converted pose.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.separate_trochanterfemur:
        fly_class = NeuroMechFlyWithSeparateTrochanterFemur
        joint_preset = SeparateTrochanterFemurJointPreset.ALL_BIOLOGICAL
    else:
        fly_class = NeuroMechFly
        joint_preset = JointPreset.ALL_BIOLOGICAL
    fly_kwargs = {}
    if args.rigging_config_path is not None:
        fly_kwargs["rigging_config_path"] = args.rigging_config_path
    if args.mesh_basedir is not None:
        fly_kwargs["mesh_basedir"] = args.mesh_basedir

    for path in sorted(args.pose_dir.glob("_manual_specs/*.yaml")):
        pose_name = path.stem
        output_dir = args.pose_dir / pose_name
        output_dir.mkdir(exist_ok=True)

        manual_pose = KinematicPose(path=path)

        output_path = output_dir / f"{manual_pose.axis_order.to_str()}.yaml"
        shutil.copyfile(path, output_path)

        logger.info(f"Converting {path}")
        for target_axis_order in AxisOrder:
            if target_axis_order == manual_pose.axis_order:
                continue

            fitted_pose = convert_pose_axis_order(
                manual_pose,
                target_axis_order,
                joint_preset=joint_preset,
                ref_fly_kwargs=fly_kwargs,
                fitted_fly_kwargs=fly_kwargs,
                fly_class=fly_class,
            )
            if not args.no_viewer:
                launch_viewer(fitted_pose, fly_class, fly_kwargs, joint_preset)
            output_path = output_dir / f"{target_axis_order.to_str()}.yaml"
            write_pose_yaml(fitted_pose, output_path, args.decimals)

            # Residuals of the written (rounded) pose against the manual one
            written_pose = KinematicPose(path=output_path)
            log_residuals(
                written_pose, manual_pose, fly_class, fly_kwargs, joint_preset
            )
