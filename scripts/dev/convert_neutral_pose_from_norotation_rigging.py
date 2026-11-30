from pathlib import Path
from tempfile import mkstemp

import yaml
import mujoco as mj
import numpy as np

from flygym.anatomy import (
    Skeleton,
    FusedTrochanterFemurJointPreset,
    JointDOF,
    ActuatedDOFPreset,
    FusedTrochanterFemurContactBodiesPreset,
)
from flygym.compose import NeuroMechFly, ActuatorType, KinematicPose, FlatGroundWorld
from flygym.rendering import launch_interactive_viewer
from flygym.utils.math import Rotation3D
from flygym.utils.pose_conversion import convert_pose_axis_order


norotation_rigging_yaml = """
c_thorax:
  pos: [0.496, 0.0, 1.3]
  quat: [1, 0, 0, 0]
  mass: 0.000307
c_head:
  pos: [0.0287, 0.0, 0.000698]
  quat: [1, 0, 0, 0]
  mass: 9.46e-05
c_rostrum:
  pos: [0.43, 0.0, -0.274]
  quat: [1, 0, 0, 0]
  mass: 1.82e-05
c_haustellum:
  pos: [-0.371, 0.0, -0.0196]
  quat: [1, 0, 0, 0]
  mass: 8.09e-06
c_abdomen12:
  pos: [-0.862, 0.0, 0.0]
  quat: [1, 0, 0, 0]
  mass: 8.57e-05
c_abdomen3:
  pos: [-0.326, 0.0, 0.04]
  quat: [1, 0, 0, 0]
  mass: 0.000107
c_abdomen4:
  pos: [-0.208, 0.0, 0.025]
  quat: [1, 0, 0, 0]
  mass: 9.75e-05
c_abdomen5:
  pos: [-0.174, 0.0, 0.009]
  quat: [1, 0, 0, 0]
  mass: 9.7e-05
c_abdomen6:
  pos: [-0.228, 0.0, 0.009]
  quat: [1, 0, 0, 0]
  mass: 6.27e-05
l_eye:
  pos: [0.231, -9.31e-10, 0.017]
  quat: [1, 0, 0, 0]
  mass: 1.25e-05
l_pedicel:
  pos: [0.429, 0.086, 0.083]
  quat: [1, 0, 0, 0]
  mass: 8.66e-07
l_funiculus:
  pos: [0.051, -0.000563, -0.0441]
  quat: [1, 0, 0, 0]
  mass: 1.1e-06
l_arista:
  pos: [0.0198, 0.0539, -0.0683]
  quat: [1, 0, 0, 0]
  mass: 1.1e-07
l_haltere:
  pos: [-0.806, 0.214, -0.149]
  quat: [1, 0, 0, 0]
  mass: 1.42e-06
l_wing:
  pos: [-0.674, 0.395, 0.081]
  quat: [1, 0, 0, 0]
  mass: 2.5e-06
r_eye:
  pos: [0.231, 9.31e-10, 0.017]
  quat: [1, 0, 0, 0]
  mass: 1.09e-05
r_pedicel:
  pos: [0.429, -0.086, 0.083]
  quat: [1, 0, 0, 0]
  mass: 8.62e-07
r_funiculus:
  pos: [0.051, 0.000563, -0.0441]
  quat: [1, 0, 0, 0]
  mass: 1.1e-06
r_arista:
  pos: [0.0198, -0.0539, -0.0683]
  quat: [1, 0, 0, 0]
  mass: 1.1e-07
r_haltere:
  pos: [-0.806, -0.214, -0.149]
  quat: [1, 0, 0, 0]
  mass: 1.42e-06
r_wing:
  pos: [-0.674, -0.395, 0.081]
  quat: [1, 0, 0, 0]
  mass: 2.5e-06
lf_coxa:
  pos: [-0.161, 0.172, -0.23]
  quat: [1, 0, 0, 0]
  mass: 4.52e-06
lf_trochanterfemur:
  pos: [-0.00181, -0.00172, -0.365]
  quat: [1, 0, 0, 0]
  mass: 6.29e-06
lf_tibia:
  pos: [-0.00465, -0.00149, -0.705]
  quat: [1, 0, 0, 0]
  mass: 2.07e-06
lf_tarsus1:
  pos: [-0.000144, -0.000952, -0.518]
  quat: [1, 0, 0, 0]
  mass: 4.65e-07
lf_tarsus2:
  pos: [0.00182, -0.000977, -0.225]
  quat: [1, 0, 0, 0]
  mass: 2.09e-07
lf_tarsus3:
  pos: [0.00136, -0.000178, -0.154]
  quat: [1, 0, 0, 0]
  mass: 1.19e-07
lf_tarsus4:
  pos: [0.00169, 0.000303, -0.0985]
  quat: [1, 0, 0, 0]
  mass: 9.27e-08
lf_tarsus5:
  pos: [0.00171, -0.000216, -0.087]
  quat: [1, 0, 0, 0]
  mass: 1.15e-07
lm_coxa:
  pos: [-0.557, 0.125, -0.482]
  quat: [1, 0, 0, 0]
  mass: 2.6e-06
lm_trochanterfemur:
  pos: [-0.000216, 0.000149, -0.181]
  quat: [1, 0, 0, 0]
  mass: 6.48e-06
lm_tibia:
  pos: [-0.000971, 5.52e-05, -0.784]
  quat: [1, 0, 0, 0]
  mass: 2.86e-06
lm_tarsus1:
  pos: [6.58e-05, -0.00037, -0.667]
  quat: [1, 0, 0, 0]
  mass: 5.25e-07
lm_tarsus2:
  pos: [0.000512, -9.8e-05, -0.292]
  quat: [1, 0, 0, 0]
  mass: 2.35e-07
lm_tarsus3:
  pos: [-2.81e-05, -0.000153, -0.16]
  quat: [1, 0, 0, 0]
  mass: 1.18e-07
lm_tarsus4:
  pos: [-0.000126, -0.000191, -0.0911]
  quat: [1, 0, 0, 0]
  mass: 6.84e-08
lm_tarsus5:
  pos: [0.000902, 9.86e-05, -0.0635]
  quat: [1, 0, 0, 0]
  mass: 1.14e-07
lh_coxa:
  pos: [-0.784, 0.087, -0.497]
  quat: [1, 0, 0, 0]
  mass: 2.56e-06
lh_trochanterfemur:
  pos: [-0.000177, -0.000227, -0.199]
  quat: [1, 0, 0, 0]
  mass: 8.75e-06
lh_tibia:
  pos: [0.000108, 0.000294, -0.836]
  quat: [1, 0, 0, 0]
  mass: 3.37e-06
lh_tarsus1:
  pos: [-8.94e-07, -0.000324, -0.684]
  quat: [1, 0, 0, 0]
  mass: 1.04e-06
lh_tarsus2:
  pos: [9.69e-05, 0.00051, -0.353]
  quat: [1, 0, 0, 0]
  mass: 3.52e-07
lh_tarsus3:
  pos: [0.000123, -0.000255, -0.175]
  quat: [1, 0, 0, 0]
  mass: 1.35e-07
lh_tarsus4:
  pos: [-0.000256, 0.000331, -0.0967]
  quat: [1, 0, 0, 0]
  mass: 9.01e-08
lh_tarsus5:
  pos: [0.000214, 5.86e-05, -0.0733]
  quat: [1, 0, 0, 0]
  mass: 1.25e-07
rf_coxa:
  pos: [-0.161, -0.172, -0.23]
  quat: [1, 0, 0, 0]
  mass: 4.52e-06
rf_trochanterfemur:
  pos: [-0.00181, 0.00172, -0.365]
  quat: [1, 0, 0, 0]
  mass: 6.29e-06
rf_tibia:
  pos: [-0.00465, 0.00149, -0.705]
  quat: [1, 0, 0, 0]
  mass: 2.07e-06
rf_tarsus1:
  pos: [-0.000144, 0.000952, -0.518]
  quat: [1, 0, 0, 0]
  mass: 4.65e-07
rf_tarsus2:
  pos: [0.00182, 0.000977, -0.225]
  quat: [1, 0, 0, 0]
  mass: 2.09e-07
rf_tarsus3:
  pos: [0.00136, 0.000178, -0.154]
  quat: [1, 0, 0, 0]
  mass: 1.19e-07
rf_tarsus4:
  pos: [0.00169, -0.000303, -0.0985]
  quat: [1, 0, 0, 0]
  mass: 9.27e-08
rf_tarsus5:
  pos: [0.00171, 0.000216, -0.087]
  quat: [1, 0, 0, 0]
  mass: 1.15e-07
rm_coxa:
  pos: [-0.557, -0.125, -0.482]
  quat: [1, 0, 0, 0]
  mass: 2.6e-06
rm_trochanterfemur:
  pos: [-0.000216, -0.000149, -0.181]
  quat: [1, 0, 0, 0]
  mass: 6.48e-06
rm_tibia:
  pos: [-0.000971, -5.52e-05, -0.784]
  quat: [1, 0, 0, 0]
  mass: 2.86e-06
rm_tarsus1:
  pos: [6.58e-05, 0.00037, -0.667]
  quat: [1, 0, 0, 0]
  mass: 5.25e-07
rm_tarsus2:
  pos: [0.000512, 9.8e-05, -0.292]
  quat: [1, 0, 0, 0]
  mass: 2.35e-07
rm_tarsus3:
  pos: [-2.81e-05, 0.000153, -0.16]
  quat: [1, 0, 0, 0]
  mass: 1.18e-07
rm_tarsus4:
  pos: [-0.000126, 0.000191, -0.0911]
  quat: [1, 0, 0, 0]
  mass: 6.84e-08
rm_tarsus5:
  pos: [0.000902, -9.86e-05, -0.0635]
  quat: [1, 0, 0, 0]
  mass: 1.14e-07
rh_coxa:
  pos: [-0.784, -0.087, -0.497]
  quat: [1, 0, 0, 0]
  mass: 2.56e-06
rh_trochanterfemur:
  pos: [-0.000177, 0.000227, -0.199]
  quat: [1, 0, 0, 0]
  mass: 8.75e-06
rh_tibia:
  pos: [0.000108, -0.000294, -0.836]
  quat: [1, 0, 0, 0]
  mass: 3.37e-06
rh_tarsus1:
  pos: [-8.94e-07, 0.000324, -0.684]
  quat: [1, 0, 0, 0]
  mass: 1.04e-06
rh_tarsus2:
  pos: [9.69e-05, -0.00051, -0.353]
  quat: [1, 0, 0, 0]
  mass: 3.52e-07
rh_tarsus3:
  pos: [0.000123, 0.000255, -0.175]
  quat: [1, 0, 0, 0]
  mass: 1.35e-07
rh_tarsus4:
  pos: [-0.000256, -0.000331, -0.0967]
  quat: [1, 0, 0, 0]
  mass: 9.01e-08
rh_tarsus5:
  pos: [0.000214, -5.86e-05, -0.0733]
  quat: [1, 0, 0, 0]
  mass: 1.25e-07
"""

norotation_neutral_pose_yaml = """
angle_unit: degree

axis_order: [roll, pitch, yaw]

joint_angles:
  c_thorax-lf_coxa-pitch : 25
  c_thorax-lf_coxa-roll : 20
  c_thorax-lf_coxa-yaw : 0
  lf_coxa-lf_trochanterfemur-pitch : -135
  lf_coxa-lf_trochanterfemur-roll : 20
  lf_trochanterfemur-lf_tibia-pitch : 75
  lf_tibia-lf_tarsus1-pitch : -10
  lf_tarsus1-lf_tarsus2-pitch : -5
  lf_tarsus2-lf_tarsus3-pitch : -5
  lf_tarsus3-lf_tarsus4-pitch : -5
  lf_tarsus4-lf_tarsus5-pitch : -5

  c_thorax-lm_coxa-pitch : 10
  c_thorax-lm_coxa-roll : 95
  c_thorax-lm_coxa-yaw : 0
  lm_coxa-lm_trochanterfemur-pitch : -135
  lm_coxa-lm_trochanterfemur-roll : -20
  lm_trochanterfemur-lm_tibia-pitch : 100
  lm_tibia-lm_tarsus1-pitch : -20
  lm_tarsus1-lm_tarsus2-pitch : -5
  lm_tarsus2-lm_tarsus3-pitch : -5
  lm_tarsus3-lm_tarsus4-pitch : -5
  lm_tarsus4-lm_tarsus5-pitch : -5
  
  c_thorax-lh_coxa-pitch : -20
  c_thorax-lh_coxa-roll : 140
  c_thorax-lh_coxa-yaw : 10
  lh_coxa-lh_trochanterfemur-pitch : -110
  lh_coxa-lh_trochanterfemur-roll : -10
  lh_trochanterfemur-lh_tibia-pitch : 100
  lh_tibia-lh_tarsus1-pitch : -5
  lh_tarsus1-lh_tarsus2-pitch : -5
  lh_tarsus2-lh_tarsus3-pitch : -5
  lh_tarsus3-lh_tarsus4-pitch : -5
  lh_tarsus4-lh_tarsus5-pitch : -5

  c_thorax-c_abdomen12-pitch : -15
  c_abdomen12-c_abdomen3-pitch : -5
  c_abdomen3-c_abdomen4-pitch : 5
  c_abdomen4-c_abdomen5-pitch : 1
  c_abdomen5-c_abdomen6-pitch : 1
  c_head-l_pedicel-roll : -15
  c_head-l_pedicel-yaw : 50
  c_head-l_pedicel-pitch : 5
  l_funiculus-l_arista-yaw : -45
  c_thorax-l_haltere-roll: 35
  c_thorax-l_haltere-yaw: 15
  c_thorax-l_wing-yaw: -8
  c_thorax-l_wing-roll: 100
  c_thorax-l_wing-pitch: -3
"""

# This script made the KinematicPosePreset.NEUTRAL pose of the wangchen2023 body
# (fused trochanterfemur), whose rigging is given above.
body_version = "wangchen2023"
joint_preset = FusedTrochanterFemurJointPreset.ALL_BIOLOGICAL
actuated_dofs = ActuatedDOFPreset.LEGS_ACTIVE_ONLY
actuator_type = ActuatorType.POSITION
actuator_position_gain = 50.0
spawn_position = (0, 0, 0.8)  # xyz in mm
spawn_rotation = Rotation3D("quat", (1, 0, 0, 0))  # wxyz in quaternion
bodysegs_with_ground_contact = (
    FusedTrochanterFemurContactBodiesPreset.LEGS_THORAX_ABDOMEN_HEAD
)


def launch_viewer(neutral_pose: KinematicPose):
    fly = NeuroMechFly(body_version=body_version)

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
    world.add_fly(
        fly,
        spawn_position,
        spawn_rotation,
        bodysegs_with_ground_contact=bodysegs_with_ground_contact,
    )

    # Compile model and get data container
    mj_model, mj_data = world.compile()

    # Launch interactive viewer
    launch_interactive_viewer(mj_model, mj_data)

    # Get final joint angles after viewer is closed
    final_joint_angles_rad_dict = {}
    for jid in range(mj_model.njnt):
        joint_name = mj.mj_id2name(mj_model, mj.mjtObj.mjOBJ_JOINT, jid)
        qposadr = mj_model.jnt_qposadr[jid]
        final_joint_angles_rad_dict[joint_name] = mj_data.qpos[qposadr]

    return final_joint_angles_rad_dict


def write_pose_yaml(pose: KinematicPose, output_path: Path):
    # Sort joint angles by joint name for consistency
    joint_angles_rad_dict = dict(sorted(pose.joint_angles_lookup_rad.items()))

    # Remove all joints on the right side since they can be mirrored from the left side
    joint_angles_rad_dict = {
        k: v
        for k, v in joint_angles_rad_dict.items()
        if JointDOF.from_name(k).child.pos[0] != "r"
    }

    # Convert to degrees for better readability in YAML file
    # Also round to the nearest integer and remove zeros
    MIN_ANGLE_RAD = np.deg2rad(0.5)
    joint_angles_deg_dict = {
        k: int(np.round(np.rad2deg(v)))
        for k, v in joint_angles_rad_dict.items()
        if abs(v) >= MIN_ANGLE_RAD
    }

    output_data = {
        "angle_unit": "degree",
        "axis_order": pose.axis_order.to_list_of_str(),
        "joint_angles": joint_angles_deg_dict,
    }

    with open(output_path, "w") as f:
        yaml.dump(output_data, f)


if __name__ == "__main__":
    norotation_rigging_path = Path(mkstemp(suffix=".yaml")[1])
    norotation_neutral_pose_path = Path(mkstemp(suffix=".yaml")[1])
    with open(norotation_rigging_path, "w") as f:
        f.write(norotation_rigging_yaml)
    with open(norotation_neutral_pose_path, "w") as f:
        f.write(norotation_neutral_pose_yaml)

    norotation_neutral_pose = KinematicPose(path=norotation_neutral_pose_path)

    fitted_pose = convert_pose_axis_order(
        pose=norotation_neutral_pose,
        target_axis_order=norotation_neutral_pose.axis_order,
        joint_preset=joint_preset,
        ref_fly_kwargs={
            "body_version": body_version,
            "rigging_config_path": norotation_rigging_path,
        },
        fitted_fly_kwargs={"body_version": body_version},
    )
    launch_viewer(fitted_pose)
    write_pose_yaml(fitted_pose, output_path=Path("neutral_rigging_with_rotation.yaml"))

    norotation_neutral_pose_path.unlink()
    norotation_rigging_path.unlink()
