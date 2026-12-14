"""Hardware-free regression checks for the V5 console.

Load only the existing pure controller and HTML renderer definitions via AST.
This deliberately avoids importing Streamlit, loading a checkpoint, or opening
a serial connection. It is not a full app, model or physical hardware test.
"""
import ast
import html
from pathlib import Path
import unittest

APP = Path(__file__).resolve().parents[1] / "src/inference/streamlit_app.py"
source = ast.parse(APP.read_text(encoding="utf-8"), filename=str(APP))
names = {"LeafBoundedSprayStateMachine", "render_telemetry_html", "render_prescription_html"}
nodes = [node for node in source.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
assert {node.name for node in nodes} == names
namespace = {"html": html}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(APP), "exec"), namespace)
Controller = namespace["LeafBoundedSprayStateMachine"]
render_telemetry = namespace["render_telemetry_html"]
render_prescription = namespace["render_prescription_html"]


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.sm = Controller()

    def step(self, time, prob=0.95, valid=True, fault=False):
        return self.sm.step(time, valid, prob, "Example disease", "Demo entry", 1.5, 18.0, fault)

    def trigger(self, time):
        self.assertEqual(self.step(time), "NONE")
        self.assertEqual(self.step(time + 0.1), "NONE")
        self.assertEqual(self.step(time + 0.2), "TURN_ON")

    def test_confirmation_and_timer(self):
        self.trigger(0)
        self.assertEqual(self.sm.state, "SPRAYING")
        self.assertEqual(self.sm.tick_timers(1.0), "NONE")
        self.assertEqual(self.sm.tick_timers(2.0), "TURN_OFF")
        self.assertEqual(self.sm.state, "COOLDOWN")
        self.assertEqual(self.step(2.5), "NONE")
        self.sm.tick_timers(4.0)
        self.assertEqual(self.sm.state, "STANDBY")

    def test_fault_blocks_new_spray(self):
        for t in range(5):
            self.assertEqual(self.step(t, fault=True), "NONE")
        self.assertEqual(self.sm.total_session_sprays, 0)
        self.assertEqual(self.sm.confirm_count, 0)

    def test_confirmation_reset(self):
        self.step(0)
        self.step(0.1)
        self.step(0.2, valid=False)
        self.assertEqual(self.sm.confirm_count, 0)
        self.assertEqual(self.step(0.3), "NONE")

    def test_two_spray_cap_and_clear(self):
        self.trigger(0)
        self.sm.tick_timers(2)
        self.sm.tick_timers(4)
        self.trigger(5)
        self.sm.tick_timers(7)
        self.sm.tick_timers(9)
        self.assertEqual(self.sm.state, "MAX_REACHED")
        for t in range(10, 14):
            self.assertEqual(self.step(t), "NONE")
        self.assertEqual(self.sm.total_session_sprays, 2)
        self.assertEqual(self.sm.total_ml_dispensed, 36.0)
        self.step(14, valid=False)
        self.step(15.1, valid=False)
        self.assertEqual(self.sm.state, "STANDBY")
        self.assertEqual(self.sm.leaf_spray_count, 0)
        self.assertEqual(self.sm.total_session_sprays, 2)

    def test_frame_ratio(self):
        self.assertEqual(self.sm.chemical_saved_pct, 0)
        self.step(0, prob=0.1)
        self.step(0.1)
        self.assertEqual(self.sm.chemical_saved_pct, 50.0)

    def test_dashboard_label_and_dosage(self):
        rec = {"crop": "Apple", "disease": "Scab", "pathogen": "Example",
               "group": "Demo", "pesticide": "Demo", "active_ingredient": "Example",
               "dosage": "UNVALIDATED_DOSAGE", "notes": "Demo"}
        sev = {"severity_pct": 10, "severity_grade": "Mild"}
        telemetry = render_telemetry(self.sm, 0, True, True, 0.5, rec, 0.95, 0.05, 20, 1.5, sev)
        self.assertIn("Healthy Frame Ratio", telemetry)
        self.assertIn("Est. water:", telemetry)
        self.assertNotIn("Chemical Saved", telemetry)
        panel = render_prescription(self.sm, True, True, rec, 0.95, 0.05, 1.5, 18.0, sev, "DRY-RUN")
        self.assertNotIn("UNVALIDATED_DOSAGE", panel)
        self.assertNotIn("Mixing Dosage", panel)


if __name__ == "__main__":
    unittest.main()
