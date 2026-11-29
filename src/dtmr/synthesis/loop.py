"""Generate reference batches, execute them, and revise rejected versions."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace

import mujoco
import numpy as np

from dtmr.tracker import Tracker, build_env
from dtmr.tracker.cli import _load_config, build_dial_args
from dtmr.tracker.env_build import build_env_config
from dtmr.utils import get_example_path, get_model_path
from .evaluation import evaluate
from .geometry import describe, render_initial_views
from .history import History, write
from .llm import Generator
from .recording import Recorder
from .reference import build


def execute(config, task, criteria, folder):
    env = build_env(config)
    args = build_dial_args(config, SimpleNamespace(seed=None, n_steps=None))
    with Recorder(env, folder) as recorder:
        Tracker(env, args).run(on_step=recorder.frame)
    with np.load(folder / "trajectory.npz", allow_pickle=False) as saved:
        episode = dict(saved)
    with np.load(config["motion_path"], allow_pickle=False) as saved:
        reference = dict(saved)
    return evaluate(env.mj_model, episode, reference, env.dt, criteria, task["judge"])


def failure(criteria, reason):
    return {"success": False, "tracking_errors": {}, "criteria": criteria,
            "rejection_reasons": [reason], "task": None}


def run_candidate(record, history, config, task, description, request, fps, seed):
    folder = history.folder(record["reference_id"], record["iteration"])
    record["status"] = "running"
    history.save(record)
    try:
        try:
            path = build(record["reference"], description, duration=request["duration"], fps=fps,
                         robot=config["model_dir"], model_file=config["model_file"], output=folder)
        except (ValueError, KeyError, TypeError, IndexError) as error:
            record["evaluation"] = failure(request["criteria"], f"Invalid reference: {error}")
        else:
            record["reference_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            run_config = config | {"motion_path": str(path), "seed": seed + record["reference_id"]}
            write(folder / "config.json", run_config)
            try:
                record["evaluation"] = execute(run_config, task, request["criteria"], folder)
            except FloatingPointError as error:
                record["evaluation"] = failure(request["criteria"], str(error))
        record["status"] = "evaluated"
    except BaseException as error:
        record["status"] = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "error"
        record["evaluation"] = failure(request["criteria"], f"{type(error).__name__}: {error}")
        raise
    finally:
        video = folder / "diagnostic_unqualified.mp4"
        record["video"] = str(video.relative_to(history.root)) if video.exists() else None
        history.save(record)
    print(f"reference={record['reference_id']} iteration={record['iteration']} "
          f"simulation_success={record['evaluation']['success']}", flush=True)


def needs_revision(record):
    return (record is None or not record["evaluation"]["success"]
            or bool(record["human_review"] and record["human_review"]["decision"] == "reject"))


def collect(args):
    task = runpy.run_path(str(args.task.resolve()))
    request = json.loads(args.request.read_text())
    inspect.signature(task["judge"]).bind(None, None, **request["criteria"]["task"])
    config = _load_config(str(args.config)) | task.get("CONFIG", {})
    if config.get("settle_pin_root"):
        raise ValueError("Dataset collection requires unpinned physical execution")
    model = mujoco.MjModel.from_xml_path(str(get_model_path(config["model_dir"], config["model_file"])))
    description = describe(model, args.keyframe, config["model_dir"])
    fps = build_env_config(config).motion_fps
    if request["duration"] <= 0 or not np.isclose(request["duration"] * fps, round(request["duration"] * fps)):
        raise ValueError("Duration must be positive and a multiple of the reference frame period")
    count = request["count"]
    batch_size = count if args.batch_size is None else args.batch_size
    if min(count, batch_size, args.attempts) < 1 or args.tool_rounds < 0:
        raise ValueError("Count, batch size and attempts must be positive; tool rounds must be nonnegative")
    context = {"instruction": request["instruction"], "robot": description,
               "duration": request["duration"], "criteria": request["criteria"], "reference_count": count}
    manifest = {"format": 4, "request": request, "task_source": args.task.read_text(),
                "config": config, "context": context, "model": args.model, "seed": args.seed,
                "api_base": os.environ.get("OPENAI_BASE_URL")}
    history = History(args.output)
    history.root.mkdir(parents=True, exist_ok=True)
    if (history.root / "run.json").exists():
        if json.loads((history.root / "run.json").read_text()) != manifest:
            raise ValueError("Output belongs to a different request; choose a new output directory")
    else:
        write(history.root / "run.json", manifest)
    robot_folder = history.root / "robot"
    robot_folder.mkdir(exist_ok=True)
    write(robot_folder / "geometry.json", description)
    views = render_initial_views(model, args.keyframe, robot_folder)
    context = context | {"initial_views": views}
    initial_views = [robot_folder / view["file"] for view in views]
    for reference_id in range(count):
        record = history.latest(reference_id)
        if record and record["status"] == "error":
            raise RuntimeError(f"Reference {reference_id} has an infrastructure error; inspect its record")
        if record and record["status"] == "running":
            record["status"] = "interrupted"
            record["evaluation"] = failure(request["criteria"], "Execution interrupted before its result was saved")
            video = history.folder(reference_id, record["iteration"]) / "diagnostic_unqualified.mp4"
            record["video"] = str(video.relative_to(history.root)) if video.exists() else None
            history.save(record)
        if record and record["status"] == "pending":
            run_candidate(record, history, config, task, description, request, fps, args.seed)
    history.publish(count)
    generator = Generator(args.model, initial_views, args.tool_rounds)
    while True:
        active = []
        for reference_id in range(count):
            previous = history.latest(reference_id)
            iteration = 0 if previous is None else previous["iteration"] + 1
            if iteration < args.attempts and needs_revision(previous):
                active.append({"reference_id": reference_id, "iteration": iteration,
                               "previous_reference": None if previous is None else {
                                   "reference_id": reference_id, "iteration": previous["iteration"],
                                   "reference": previous["reference"]},
                               "last_evaluation": None if previous is None else previous["evaluation"],
                               "human_review": None if previous is None else previous["human_review"]})
        if not active:
            break
        # Every reference in this round executes before the next round of revisions.
        for start in range(0, len(active), batch_size):
            batches = history.root / "batches"
            index = max((int(p.name) for p in batches.glob("[0-9]*") if p.is_dir()), default=-1) + 1
            output = batches / f"{index:06d}"
            output.mkdir(parents=True)
            items = active[start:start + batch_size]
            proposals = generator.propose(context, items, history, output)
            records = []
            for proposal in proposals:
                item = next(item for item in items if item["reference_id"] == proposal["reference_id"])
                record = {"reference_id": item["reference_id"], "iteration": item["iteration"],
                          "batch": index, "reference": proposal["reference"], "reference_sha256": None,
                          "status": "pending", "evaluation": failure(request["criteria"], "Not executed yet"),
                          "video": None, "human_review": None}
                history.save(record)
                records.append(record)
            for record in records:
                run_candidate(record, history, config, task, description, request, fps, args.seed)
                history.publish(count)
    accepted, pending = history.publish(count)
    print(f"Accepted: {accepted}; awaiting human review: {pending}. Watch {history.root / 'review.html'}")
    print("After rejecting a reference, resume this command to revise it. --attempts bounds versions per reference.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True, help="Trusted Python task judge")
    parser.add_argument("--request", type=Path, required=True, help="Human instruction, count, duration and criteria")
    parser.add_argument("--config", type=Path, default=get_example_path("unitree_g1_release_warp.yaml"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, help="References per generation request; defaults to the requested count")
    parser.add_argument("--attempts", type=int, default=3, help="Maximum versions per reference, including the first")
    parser.add_argument("--tool-rounds", type=int, default=8, help="History retrieval rounds per generation request")
    parser.add_argument("--keyframe", default="home")
    parser.add_argument("--seed", type=int, default=0)
    collect(parser.parse_args())


if __name__ == "__main__":
    main()
