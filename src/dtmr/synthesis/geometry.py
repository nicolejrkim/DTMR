"""Compiled MJCF kinematics and initial-pose views for the model context."""
import hashlib
import json

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .history import write


def initial_data(model, keyframe):
    data = mujoco.MjData(model)
    data.qpos[:] = model.keyframe(keyframe).qpos
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    return data


def describe(model, keyframe, robot_name):
    data = initial_data(model, keyframe)
    joints = [i for i in range(model.njnt) if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
    joints.sort(key=lambda i: int(model.jnt_qposadr[i]))
    if model.nq != 7 + len(joints):
        raise ValueError("Reference generation needs one free root and scalar robot joints")
    root = int(np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0])
    if model.jnt_qposadr[root] != 0:
        raise ValueError("The floating root must occupy the first seven qpos coordinates")
    return {
        "name": robot_name,
        "initial_keyframe": keyframe,
        "root_position": data.qpos[:3].tolist(),
        "root_quaternion_wxyz": data.qpos[3:7].tolist(),
        "root_joint": {"name": model.joint(root).name, "body_id": int(model.jnt_bodyid[root])},
        "frames": {
            "world_body_id": 0,
            "handedness": "right-handed",
            "quaternions": "wxyz; maps local vectors into the stated parent/world frame",
            "body_reference_poses": "relative to the parent body at joint reference coordinates",
            "joint_anchors_and_axes": "expressed in the joint's body-local frame",
            "joint_motion": "hinge: right-hand rotation by q-reference; slide: axis translation by q-reference",
            "joint_limits": "range applies only when limited is true",
            "initial_link_poses": "world frame at the supplied initial keyframe",
            "length_unit": "metres",
            "gravity_world_m_s2": model.opt.gravity.tolist(),
        },
        "joints": {model.joint(i).name: {
            "type": "hinge" if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE else "slide",
            "unit": "radians" if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE else "metres",
            "body_id": int(model.jnt_bodyid[i]),
            "position_in_body_m": model.jnt_pos[i].tolist(),
            "axis_in_body": model.jnt_axis[i].tolist(),
            "initial_world_anchor_m": data.xanchor[i].tolist(),
            "initial_world_axis": data.xaxis[i].tolist(),
            "reference": float(model.qpos0[model.jnt_qposadr[i]]),
            "home": float(data.qpos[model.jnt_qposadr[i]]),
            "limited": bool(model.jnt_limited[i]),
            "range": model.jnt_range[i].tolist(),
        } for i in joints},
        "links": [{
            "id": i, "name": model.body(i).name, "parent_id": int(model.body_parentid[i]),
            "reference_position_in_parent_m": model.body_pos[i].tolist(),
            "reference_quaternion_in_parent_wxyz": model.body_quat[i].tolist(),
            "initial_world_position_m": data.xpos[i].tolist(),
            "initial_world_quaternion_wxyz": data.xquat[i].tolist(),
        } for i in range(1, model.nbody)],
    }


def render_initial_views(model, keyframe, output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "views.json").exists():
        return json.loads((output / "views.json").read_text())
    data = initial_data(model, keyframe)
    visible = model.geom_bodyid != 0
    if not visible.any():
        raise ValueError("Cannot frame initial views: the robot has no geometry")
    positions, radii = data.geom_xpos[visible], model.geom_rbound[visible, None]
    lower, upper = (positions - radii).min(axis=0), (positions + radii).max(axis=0)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (lower + upper) / 2
    camera.distance, camera.elevation = float(2 * (upper - lower).max()), -15
    renderer = mujoco.Renderer(model, height=480, width=640)
    views = []
    try:
        for azimuth in (0, 90, 180):
            camera.azimuth = azimuth
            renderer.update_scene(data, camera=camera)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 640, 32), fill="black")
            draw.text((8, 8), f"INITIAL POSE | azimuth={azimuth} deg | elevation=-15 deg", fill="white")
            path = output / f"initial_{azimuth:03d}.jpg"
            image.save(path, quality=90)
            views.append({"file": path.name, "azimuth_deg": azimuth, "elevation_deg": -15,
                          "lookat_world_m": camera.lookat.tolist(), "distance_m": camera.distance,
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    finally:
        renderer.close()
    write(output / "views.json", views)
    return views
