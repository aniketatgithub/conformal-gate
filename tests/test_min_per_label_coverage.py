import json
import tempfile
import unittest
from pathlib import Path

from conformal_gate.cli import main


class MinPerLabelCoverageTests(unittest.TestCase):
    def test_min_per_label_coverage_gate(self):
        cal = [
            {"score": 0.9, "correct": True},
            {"score": 0.85, "correct": True},
            {"score": 0.2, "correct": False},
        ]
        ev = [
            {"score": 0.9, "correct": True},
            {"score": 0.9, "correct": False},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            cal_p = Path(tmp) / "cal.json"
            gate_p = Path(tmp) / "gate.json"
            ev_p = Path(tmp) / "ev.json"
            cal_p.write_text(json.dumps(cal), encoding="utf-8")
            ev_p.write_text(json.dumps(ev), encoding="utf-8")
            self.assertEqual(main(["calibrate", str(cal_p), "--alpha", "0.5", "--out", str(gate_p)]), 0)
            self.assertEqual(
                main(["evaluate", "--gate", str(gate_p), "--input", str(ev_p), "--min-per-label-coverage", "0.99"]),
                2,
            )


if __name__ == "__main__":
    unittest.main()
