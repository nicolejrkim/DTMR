"""Record execution at its physical clock, including partial rollouts."""
import json
import subprocess

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw


class Recorder:
    def __init__(self, env, output):
        model, dt = env.mj_model, env.n_frames * env.timestep
        self.model, self.dt, self.output = model, dt, output
        self.joint_range, self.action_scale = np.asarray(env.joint_range), env.action_scale
        (output / "action_contract.json").write_text(json.dumps({
            "action": "PD joint position targets in radians; action[i] acts from state[i] to state[i+1]",
            "joint_names": env.actuator_joint_names, "dt": dt, "phase_control_dt": env.dt,
            "normalized_joint_range": self.joint_range.tolist(), "action_scale": env.action_scale,
            "inner_rate_pd": env.inner_rate_pd, "kp": list(env.config.kp), "kd": list(env.config.kd),
        }, indent=2))
        self.data = mujoco.MjData(model)
        self.renderer = mujoco.Renderer(model, height=480, width=640)
        self.camera = mujoco.MjvCamera()
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 2.8, 135, -15
        self.rows = []
        self.journal = (output / "execution.jsonl").open("w", buffering=1)
        self.stderr = (output / "video.log").open("w")
        self.video = subprocess.Popen([
            imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "640x480",
            "-framerate", str(1 / dt), "-i", "-", "-an", "-c:v", "libx264",
            "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-g", "1",
            "-movflags", "frag_keyframe+empty_moov+default_base_moof",
            str(output / "diagnostic_unqualified.mp4"),
        ], stdin=subprocess.PIPE, stderr=self.stderr)

    def __enter__(self):
        return self

    def frame(self, state, phase, action, stage):
        qpos, qvel = state.qpos.numpy()[0].copy(), state.qvel.numpy()[0].copy()
        if not np.isfinite(np.r_[qpos, qvel, phase]).all():
            raise FloatingPointError("Nonfinite simulated state; previous frames retained")
        index = len(self.rows)
        row = dict(time=index * self.dt, phase=float(phase), stage=stage,
                   qpos=qpos.tolist(), qvel=qvel.tolist(),
                   action=None if action is None else np.asarray(action).tolist())
        self.journal.write(json.dumps(row, allow_nan=False) + "\n")
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)
        row["body_positions"] = self.data.xpos.copy()
        self.rows.append(row)
        self.camera.lookat[:] = qpos[:3]
        self.renderer.update_scene(self.data, camera=self.camera)
        frame = Image.fromarray(self.renderer.render())
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, 640, 32), fill="black")
        draw.text((8, 8), f"UNQUALIFIED SIMULATION | t={row['time']:.2f}s | phase={phase:.3f} | {stage}", fill="white")
        self.video.stdin.write(np.asarray(frame).tobytes())
        self.video.stdin.flush()
        if index % max(1, round(1 / self.dt)) == 0:
            frame.save(self.output / f"frame_{index:06d}.jpg")
        frame.save(self.output / "last.jpg")

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.video.stdin.close()
            code = self.video.wait(timeout=30)
        finally:
            self.stderr.close()
            self.journal.close()
            self.renderer.close()
            if self.rows:
                rows = self.rows
                actions = np.array([r["action"] for r in rows[1:]]).reshape(-1, self.model.nu + 1)
                lo, hi = self.joint_range.T
                joint_targets = np.clip(lo + (actions[:, :-1] * self.action_scale + 1) * (hi - lo) / 2, lo, hi)
                np.savez_compressed(self.output / "trajectory.npz",
                    qpos=np.array([r["qpos"] for r in rows]),
                    qvel=np.array([r["qvel"] for r in rows]),
                    time=np.array([r["time"] for r in rows]),
                    phase=np.array([r["phase"] for r in rows]),
                    body_positions=np.array([r["body_positions"] for r in rows]),
                    actions=joint_targets, mppi_actions=actions,
                    stages=np.array([r["stage"] for r in rows[1:]]))
        if code and exc_type is None:
            raise RuntimeError(f"Video encoder exited {code}; see {self.output / 'video.log'}")
