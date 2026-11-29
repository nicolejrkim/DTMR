"""Tracking gates plus a task-owned judge, both outside model control."""
import numpy as np
from scipy.spatial.transform import Rotation


def evaluate(model, episode, reference, dt, criteria, judge):
    track = np.r_[False, episode["stages"] == "track"]
    qpos, phase = episode["qpos"][track], episode["phase"][track]
    if len(qpos) == 0:
        return {"success": False, "tracking_errors": {}, "criteria": criteria,
                "rejection_reasons": ["No tracking steps executed"], "task": None}
    source_time = phase * reference["timestamps"][-1]
    target = np.column_stack([np.interp(source_time, reference["timestamps"], column)
                              for column in reference["qpos"].T])
    tilt = Rotation.from_quat(qpos[:, [4, 5, 6, 3]]).apply([0, 0, 1])[:, 2]
    metrics = {
        "phase_end": float(phase[-1]),
        "root_rmse_m": float(np.sqrt(np.mean(np.sum((qpos[:, :3] - target[:, :3]) ** 2, axis=1)))),
        "joint_rmse_rad": float(np.sqrt(np.mean((qpos[:, 7:] - target[:, 7:]) ** 2))),
        "min_root_height_m": float(episode["qpos"][:, 2].min()),
        "min_up_z": float(tilt.min()),
    }
    failures = []
    if phase[-1] < 1 - dt / reference["timestamps"][-1] - 1e-6:
        failures.append("Reference did not finish within the physical step budget")
    for name, (low, high) in criteria["tracking"].items():
        if not np.isfinite(metrics[name]) or not low <= metrics[name] <= high:
            failures.append(f"{name}={metrics[name]:.4g}, required [{low}, {high}]")
    task = judge(model, episode, **criteria["task"])
    if type(task["success"]) is not bool:
        raise TypeError("Task judge must return a boolean success")
    if not task["success"]:
        failures.append("Task judge rejected the measured outcome; see task measurements")
    return {"success": not failures, "tracking_errors": metrics, "criteria": criteria,
            "rejection_reasons": failures, "task": task}
