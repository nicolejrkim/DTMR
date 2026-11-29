"""Versioned references, execution records, and human review."""
import argparse
from contextlib import contextmanager
import fcntl
from html import escape
import json
from pathlib import Path
import shlex


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


class History:
    def __init__(self, root):
        self.root = Path(root).resolve()

    @contextmanager
    def locked(self):
        with (self.root / ".history.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def folder(self, reference_id, iteration):
        return self.root / f"{reference_id:06d}" / f"{iteration:02d}"

    def records(self, reference_id):
        records = []
        for path in sorted((self.root / f"{reference_id:06d}").glob("*/record.json"),
                           key=lambda path: int(path.parent.name)):
            record = json.loads(path.read_text())
            review = path.with_name("human_review.json")
            record["human_review"] = json.loads(review.read_text()) if review.exists() else None
            records.append(record)
        return records

    def latest(self, reference_id):
        records = self.records(reference_id)
        return records[-1] if records else None

    def save(self, record):
        with self.locked():
            folder = self.folder(record["reference_id"], record["iteration"])
            folder.mkdir(parents=True, exist_ok=True)
            write(folder / "record.json", record)

    def get(self, reference_id, iteration=None, include_video=True):
        records = self.records(reference_id)
        if iteration is not None:
            records = [record for record in records if record["iteration"] == iteration]
        if not records:
            raise ValueError(f"No history for reference {reference_id}, iteration {iteration}")
        images = []
        for record in records:
            folder = self.folder(reference_id, record["iteration"])
            if include_video and record["video"]:
                frames = sorted(folder.glob("frame_*.jpg"))
                if (folder / "last.jpg").exists():
                    frames.append(folder / "last.jpg")
                if frames:
                    count = min(4, len(frames))
                    indices = [round(i * (len(frames) - 1) / max(1, count - 1)) for i in range(count)]
                    images.extend(frames[i] for i in indices)
        return {"records": records, "video_frames": [str(path.relative_to(self.root)) for path in images]}, images

    def review(self, reference_id, iteration, decision, feedback):
        with self.locked():
            record = self.latest(reference_id)
            if record is None or record["iteration"] != iteration:
                raise ValueError("Review must name the latest iteration of an existing reference")
            if record["status"] != "evaluated" or not record["evaluation"]["success"]:
                raise ValueError("Only automatically successful executions can enter human review")
            write(self.folder(reference_id, iteration) / "human_review.json",
                  {"decision": decision, "feedback": feedback,
                   "reference_sha256": record["reference_sha256"]})

    def publish(self, count):
        with self.locked():
            latest = [record for i in range(count) if (record := self.latest(i)) is not None]
            passed = [record for record in latest if record["evaluation"]["success"]]
            accepted = [record for record in passed if record["human_review"]
                        and record["human_review"]["decision"] == "approve"]
            pending = [record for record in passed if record["human_review"] is None]
            for name, records in (("accepted", accepted), ("simulation_passed", passed), ("review_queue", pending)):
                write(self.root / f"{name}.json", [f"{r['reference_id']:06d}/{r['iteration']:02d}" for r in records])
            cards = []
            for record in latest:
                identity = f"{record['reference_id']:06d}/{record['iteration']:02d}"
                review = record["human_review"]
                status = review["decision"] if review else ("needs human review" if record in pending else record["status"])
                video = f'<video controls preload="metadata" src="{escape(record["video"], quote=True)}"></video>' if record["video"] else "<p>No execution video.</p>"
                commands = ""
                if record in pending:
                    command = (f"dtmr-review {shlex.quote(str(self.root))} --reference {record['reference_id']} "
                               f"--iteration {record['iteration']} --decision ")
                    commands = f"<pre>{escape(command + 'approve')}\n{escape(command + 'reject --feedback REASON')}</pre>"
                cards.append(f"<section><h2>{identity}: {escape(status)}</h2>{video}"
                             f"<pre>{escape(json.dumps(record['evaluation'], indent=2))}</pre>{commands}</section>")
            (self.root / "review.html").write_text(
                '<!doctype html><meta charset="utf-8"><title>Reference review</title>'
                '<style>body{max-width:960px;margin:40px auto;font:16px system-ui}video{width:100%}'
                'pre{white-space:pre-wrap}section{margin-bottom:48px}</style>'
                '<h1>Review simulated references</h1><p>Watch the complete video and inspect the criteria. '
                'Use the command below each pending reference to record your decision.</p>' + ''.join(cards))
            return len(accepted), len(pending)


def main():
    parser = argparse.ArgumentParser(description="Record a decision after watching review.html")
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=int, required=True)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--decision", choices=("approve", "reject"), required=True)
    parser.add_argument("--feedback", default="")
    args = parser.parse_args()
    history = History(args.output)
    history.review(args.reference, args.iteration, args.decision, args.feedback)
    request = json.loads((history.root / "run.json").read_text())["request"]
    accepted, pending = history.publish(request["count"])
    print(f"Accepted: {accepted}; awaiting human review: {pending}")


if __name__ == "__main__":
    main()
