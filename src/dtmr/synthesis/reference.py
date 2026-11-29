"""Sparse robot keyframes to the upstream RobotMotion format."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from dtmr.data.robot_motion import RobotMotion, write_reference


def build(proposal, description, *, duration, fps, robot, model_file, output):
    frames = proposal["keyframes"]
    times = np.array([frame["time"] for frame in frames], dtype=float)
    if (len(times) < 2 or not np.isfinite(times).all() or times[0] != 0
            or not np.isclose(times[-1], duration) or np.any(np.diff(times) <= 0)):
        raise ValueError("Keyframe times must increase strictly from zero to the requested duration")
    names = list(description["joints"])
    home = np.array([description["joints"][name]["home"] for name in names])
    joint_pos = np.tile(home, (len(frames), 1))
    for row, frame in zip(joint_pos, frames):
        for name, angle in frame["joints"].items():
            row[names.index(name)] = angle
    root_pos = np.asarray([frame["root_position"] for frame in frames], dtype=float)
    root_quat = np.asarray([frame["root_quaternion_wxyz"] for frame in frames], dtype=float)
    # RobotMotion checks shapes and quaternion normalization before interpolation.
    RobotMotion(root_pos, root_quat, joint_pos, names, fps)
    ranges = np.array([description["joints"][name]["range"] for name in names])
    limited = np.array([description["joints"][name]["limited"] for name in names])
    if (not all(np.isfinite(x).all() for x in (joint_pos, root_pos, root_quat))
            or np.any(limited & (joint_pos < ranges[:, 0]))
            or np.any(limited & (joint_pos > ranges[:, 1]))):
        raise ValueError("Reference contains nonfinite values or joints outside the model limits")
    if (not np.allclose(root_pos[0], description["root_position"], atol=1e-6)
            or abs(np.dot(root_quat[0], description["root_quaternion_wxyz"])) < 1 - 1e-6
            or not np.allclose(joint_pos[0], home, atol=1e-6)):
        raise ValueError("The first keyframe must be the supplied initial pose")
    grid = np.arange(round(duration * fps) + 1) / fps
    quat_xyzw = Slerp(times, Rotation.from_quat(root_quat[:, [1, 2, 3, 0]]))(grid).as_quat()
    motion = RobotMotion(PchipInterpolator(times, root_pos)(grid), quat_xyzw[:, [3, 0, 1, 2]],
                         PchipInterpolator(times, joint_pos)(grid), names, fps)
    path = write_reference(motion, robot=robot, model_file=model_file,
                           target_fps=fps, out_dir=output, name="reference", max_unmatched=0)
    with np.load(path, allow_pickle=False) as saved:
        arrays = dict(saved)
    arrays["qvel"][0] = 0  # Every candidate starts at rest, independently of its first motion segment.
    np.savez_compressed(path, **arrays)
    return path
