"""Reference batches with on-demand history through the Responses API."""
import base64
import json

from openai import OpenAI


SYSTEM = """Generate or revise the requested robot references. Return JSON:
{"references": [{"reference_id": 0, "reference": {"keyframes": [...]}}]}.
Return exactly the requested IDs. Each keyframe has time (seconds), root_position
(world metres), root_quaternion_wxyz (unit quaternion), and joints (joint-name to
absolute coordinates in the units specified by the robot). Omitted joints use
their supplied initial values. Start at time zero in the supplied pose at rest;
end at the requested duration. Translation
and joints use PCHIP; orientations use SLERP. Produce diverse task-valid motions.
The human's criteria, simulator and judge are fixed. Each work item includes the
previous reference, its ID/iteration and last evaluation. Use get_reference_history
to inspect ANY earlier reference and iteration, including video frames and human
feedback. History persists across batches. Only edit reference data, never code,
criteria or approvals. Use the robot's kinematic tree, body-local joint axes and
anchors, reference coordinates, initial world link poses and initial-view images.
Body reference transforms and initial world poses are different frames; follow
the supplied frame conventions. Camera azimuths are MuJoCo world-camera settings,
not anatomical front/side labels. All references execute before the next repair batch."""

HISTORY_TOOL = {"type": "function", "name": "get_reference_history",
    "description": "Read a saved reference's iterations, tracking errors, human criteria, rejection reasons, human review and video. Null iteration reads all versions; include_video attaches sampled video frames.",
    "strict": True,
    "parameters": {"type": "object", "properties": {
        "reference_id": {"type": "integer", "minimum": 0},
        "iteration": {"type": ["integer", "null"], "minimum": 0},
        "include_video": {"type": "boolean"}},
        "required": ["reference_id", "iteration", "include_video"], "additionalProperties": False}}


def image_content(path, label):
    return [{"type": "input_text", "text": label},
            {"type": "input_image", "image_url": "data:image/jpeg;base64," +
             base64.b64encode(path.read_bytes()).decode()}]


class Generator:
    def __init__(self, model, initial_views, tool_rounds=8):
        self.model, self.tool_rounds = model, tool_rounds
        self.initial_views = initial_views
        self.client = OpenAI(max_retries=0, timeout=180)

    def propose(self, context, items, history, output):
        latest = [record for i in range(context["reference_count"])
                  if (record := history.latest(i)) is not None]
        request = {"task": context, "references_to_generate": items,
                   "latest_results": [{"reference_id": r["reference_id"], "iteration": r["iteration"],
                                       "success": r["evaluation"]["success"],
                                       "human_review": r["human_review"]} for r in latest]}
        (output / "request.json").write_text(json.dumps(request, indent=2, allow_nan=False))
        content = [{"type": "input_text", "text": json.dumps(request, allow_nan=False)}]
        for path in self.initial_views:
            content.extend(image_content(path, f"Initial robot pose: {path.name}"))
        messages = [{"role": "user", "content": content}]
        for step in range(self.tool_rounds + 1):
            response = self.client.responses.create(
                model=self.model, instructions=SYSTEM, input=messages,
                tools=[HISTORY_TOOL], text={"format": {"type": "json_object"}}, store=False)
            (output / f"response_{step:02d}.json").write_text(response.model_dump_json(indent=2))
            if response.status != "completed":
                raise RuntimeError(f"Incomplete API response: {response.status}; see {output}")
            calls = [item for item in response.output if item.type == "function_call"]
            if not calls:
                proposals = json.loads(response.output_text)["references"]
                expected = {item["reference_id"] for item in items}
                if len(proposals) != len(expected) or {p["reference_id"] for p in proposals} != expected:
                    raise ValueError("The model must return each requested reference ID exactly once")
                return proposals
            if step == self.tool_rounds:
                raise RuntimeError("History tool-call budget exhausted")
            messages.extend(response.output)
            images = []
            for number, call in enumerate(calls):
                if call.name != HISTORY_TOOL["name"]:
                    raise ValueError(f"Unknown tool: {call.name}")
                try:
                    result, frames = history.get(**json.loads(call.arguments))
                except ValueError as error:
                    result, frames = {"error": str(error)}, []
                (output / f"history_{step:02d}_{number:02d}.json").write_text(json.dumps(result, indent=2))
                messages.append({"type": "function_call_output", "call_id": call.call_id,
                                 "output": json.dumps(result, allow_nan=False)})
                for frame in frames:
                    images.extend(image_content(frame, str(frame.relative_to(history.root))))
            if images:
                messages.append({"role": "user", "content": images})
