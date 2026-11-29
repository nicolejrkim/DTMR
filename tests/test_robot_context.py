"""Frame conventions and initial-image delivery; no GPU rollout required."""
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from dtmr.synthesis.geometry import describe
from dtmr.synthesis.llm import Generator


class RobotContextTests(unittest.TestCase):
    def test_joint_axis_uses_the_rotated_body_frame(self):
        model = mujoco.MjModel.from_xml_string('''
        <mujoco>
          <compiler angle="radian"/>
          <worldbody>
            <body name="base" pos="0 0 1">
              <freejoint name="root"/>
              <geom type="sphere" size="0.1" mass="1"/>
              <body name="arm" pos="0.4 0 0" quat="0.7071067812 0 0 0.7071067812">
                <joint name="elbow" axis="1 0 0" ref="0.1" limited="true" range="-1 1"/>
                <geom type="capsule" size="0.05 0.2" mass="1"/>
              </body>
            </body>
          </worldbody>
          <keyframe><key name="home" qpos="0 0 1 1 0 0 0 0.3"/></keyframe>
        </mujoco>''')
        context = describe(model, "home", "fixture")
        joint = context["joints"]["elbow"]
        np.testing.assert_allclose(joint["axis_in_body"], [1, 0, 0])
        np.testing.assert_allclose(joint["initial_world_axis"], [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(joint["initial_world_anchor_m"], [0.4, 0, 1], atol=1e-9)
        self.assertAlmostEqual(joint["reference"], 0.1)
        self.assertAlmostEqual(joint["home"], 0.3)
        arm = next(link for link in context["links"] if link["name"] == "arm")
        self.assertEqual(arm["parent_id"], model.body("base").id)

    def test_generation_and_repair_both_receive_initial_images(self):
        response = SimpleNamespace(status="completed", output=[],
            output_text=json.dumps({"references": [{"reference_id": 0, "reference": {"keyframes": []}}]}),
            model_dump_json=lambda **kwargs: "{}")
        with TemporaryDirectory() as temporary, patch("dtmr.synthesis.llm.OpenAI") as client:
            root = Path(temporary)
            views = [root / f"initial_{angle:03d}.jpg" for angle in (0, 90, 180)]
            for i, path in enumerate(views):
                path.write_bytes(f"view-{i}".encode())
            client.return_value.responses.create.return_value = response
            generator = Generator("fixture-model", views)
            history = SimpleNamespace(latest=lambda reference_id: None)
            for iteration in (0, 1):
                output = root / str(iteration)
                output.mkdir()
                item = {"reference_id": 0, "iteration": iteration,
                        "previous_reference": None if iteration == 0 else {"reference_id": 0, "iteration": 0}}
                generator.propose({"reference_count": 1}, [item], history, output)
                content = client.return_value.responses.create.call_args.kwargs["input"][0]["content"]
                images = [part["image_url"] for part in content if part["type"] == "input_image"]
                self.assertEqual([base64.b64decode(url.split(",", 1)[1]) for url in images],
                                 [path.read_bytes() for path in views])


if __name__ == "__main__":
    unittest.main()
