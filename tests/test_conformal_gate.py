import contextlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from conformal_gate import Gate, calibrate, conformal_quantile, load_records, sweep_alphas  # noqa: E402
from conformal_gate.cli import main as cli_main  # noqa: E402
from conformal_gate.demo import simulated_judge_records  # noqa: E402


def score_records(pairs):
    return [{"score": s, "correct": c} for s, c in pairs]


class QuantileTests(unittest.TestCase):
    def test_finite_sample_corrected_rank(self):
        # n=9, alpha=0.1 -> rank ceil(10*0.9)=9 -> max score
        self.assertEqual(conformal_quantile([i / 10 for i in range(9)], 0.1), 0.8)

    def test_rank_rounds_up(self):
        # n=19, alpha=0.1 -> rank ceil(20*0.9)=18 -> 18th smallest
        scores = [i / 100 for i in range(19)]
        self.assertEqual(conformal_quantile(scores, 0.1), 0.17)

    def test_too_small_calibration_is_infinite(self):
        self.assertTrue(math.isinf(conformal_quantile([0.1, 0.2], 0.1)))

    def test_alpha_validation(self):
        for bad in (0.0, 1.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                conformal_quantile([0.5], bad)

    def test_empty_calibration_rejected(self):
        with self.assertRaises(ValueError):
            calibrate([])


class ScoreModeTests(unittest.TestCase):
    def setUp(self):
        # Confident and mostly right: qhat lands well below 0.5.
        self.gate = calibrate(simulated_judge_records(400, seed=7), alpha=0.1)

    def test_high_score_emits(self):
        d = self.gate.decide_record({"score": 0.99})
        self.assertEqual(d["decision"], "emit")
        self.assertEqual(d["prediction_set"], ["correct"])

    def test_low_score_abstains(self):
        d = self.gate.decide_record({"score": 0.5})
        self.assertEqual(d["decision"], "abstain")

    def test_confidently_wrong_abstains_with_reason(self):
        gate = calibrate(score_records([(0.99, True)] * 99 + [(0.99, False)]), alpha=0.5)
        d = gate.decide_record({"score": 0.01})
        self.assertEqual(d["decision"], "abstain")
        self.assertEqual(d["prediction_set"], ["incorrect"])
        self.assertIn("confidently wrong", d["reason"])

    def test_held_out_coverage_tracks_alpha(self):
        stats = self.gate.evaluate(simulated_judge_records(2000, seed=123))
        self.assertGreaterEqual(stats["coverage"], 0.87)  # target 0.90, seeded sim
        self.assertLessEqual(stats["marginal_emitted_error"], 0.13)
        self.assertGreater(stats["emit_rate"], 0.3)

    def test_smaller_alpha_abstains_more(self):
        strict = calibrate(simulated_judge_records(400, seed=7), alpha=0.02)
        held = simulated_judge_records(400, seed=8)
        self.assertLess(strict.evaluate(held)["emit_rate"], self.gate.evaluate(held)["emit_rate"])

    def test_tiny_calibration_always_abstains_and_warns(self):
        gate = calibrate(score_records([(0.99, True), (0.98, True)]), alpha=0.1)
        self.assertTrue(math.isinf(gate.qhat))
        self.assertTrue(gate.warnings)
        self.assertEqual(gate.decide_record({"score": 0.999})["decision"], "abstain")


class ProbsModeTests(unittest.TestCase):
    def setUp(self):
        records = []
        for i in range(200):
            label = "A" if i % 10 else "B"  # 90% A at p=0.9: calibrated-ish
            records.append({"probs": {"A": 0.9, "B": 0.1}, "label": label})
        self.gate = calibrate(records, alpha=0.1)

    def test_singleton_emits_label(self):
        d = self.gate.decide_record({"probs": {"A": 0.95, "B": 0.05}})
        self.assertEqual((d["decision"], d["emitted_label"]), ("emit", "A"))

    def test_ambiguous_abstains(self):
        d = self.gate.decide_record({"probs": {"A": 0.55, "B": 0.45}})
        self.assertEqual(d["decision"], "abstain")
        self.assertEqual(sorted(d["prediction_set"]), ["A", "B"])

    def test_unnormalised_probs_are_normalised(self):
        d = self.gate.decide_record({"probs": {"A": 19.0, "B": 1.0}})
        self.assertEqual(d["decision"], "emit")

    def test_evaluate_metrics_hand_checked(self):
        records = [
            {"probs": {"A": 0.95, "B": 0.05}, "label": "A"},  # emit, right, covered
            {"probs": {"A": 0.95, "B": 0.05}, "label": "B"},  # emit, wrong, not covered
            {"probs": {"A": 0.55, "B": 0.45}, "label": "B"},  # abstain, covered
            {"probs": {"A": 0.55, "B": 0.45}, "label": "A"},  # abstain, covered
        ]
        stats = self.gate.evaluate(records)
        self.assertEqual(stats["coverage"], 0.75)
        self.assertEqual(stats["emit_rate"], 0.5)
        self.assertEqual(stats["selective_error"], 0.5)
        self.assertEqual(stats["marginal_emitted_error"], 0.25)


class ValidationTests(unittest.TestCase):
    def test_mixed_modes_rejected(self):
        with self.assertRaises(ValueError):
            calibrate([{"score": 0.9, "correct": True}, {"probs": {"A": 1.0}, "label": "A"}])

    def test_mode_mismatch_at_decide_rejected(self):
        gate = calibrate(simulated_judge_records(50, seed=1), alpha=0.1)
        with self.assertRaises(ValueError):
            gate.decide_record({"probs": {"A": 0.9, "B": 0.1}})

    def test_bad_score_rejected(self):
        for bad in (-0.1, 1.1, "high", True):
            with self.assertRaises(ValueError):
                calibrate([{"score": bad, "correct": True}])

    def test_missing_label_rejected(self):
        with self.assertRaises(ValueError):
            calibrate([{"score": 0.9}])
        with self.assertRaises(ValueError):
            calibrate([{"probs": {"A": 0.9, "B": 0.1}}])

    def test_unknown_label_rejected(self):
        with self.assertRaises(ValueError):
            calibrate([{"probs": {"A": 0.9, "B": 0.1}, "label": "C"}])


class ShiftTests(unittest.TestCase):
    def setUp(self):
        self.gate = calibrate(simulated_judge_records(400, seed=7), alpha=0.1)

    def test_same_distribution_no_warning(self):
        result = self.gate.check_shift(simulated_judge_records(300, seed=42))
        self.assertFalse(result["warning"])

    def test_degraded_scores_warn(self):
        result = self.gate.check_shift(simulated_judge_records(300, seed=42, a=2.0, b=5.0))
        self.assertTrue(result["warning"])


class PersistenceAndCliTests(unittest.TestCase):
    def test_gate_json_round_trip(self):
        gate = calibrate(simulated_judge_records(100, seed=3), alpha=0.1)
        clone = Gate.from_dict(json.loads(json.dumps(gate.to_dict())))
        self.assertEqual(clone.qhat, gate.qhat)
        self.assertEqual(clone.decide_record({"score": 0.99}), gate.decide_record({"score": 0.99}))

    def test_infinite_qhat_round_trip(self):
        gate = calibrate(score_records([(0.99, True)]), alpha=0.1)
        clone = Gate.from_dict(json.loads(json.dumps(gate.to_dict())))
        self.assertTrue(math.isinf(clone.qhat))

    def test_cli_calibrate_decide_evaluate_shift_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal = os.path.join(tmp, "cal.jsonl")
            gate_path = os.path.join(tmp, "gate.json")
            with open(cal, "w") as fh:
                for r in simulated_judge_records(200, seed=5):
                    fh.write(json.dumps(r) + "\n")
            self.assertEqual(cli_main(["calibrate", cal, "--alpha", "0.1", "--out", gate_path]), 0)
            self.assertEqual(cli_main(["decide", "--gate", gate_path, "--score", "0.99"]), 0)
            self.assertEqual(cli_main(["decide", "--gate", gate_path, "--score", "0.5"]), 2)
            self.assertEqual(cli_main(["evaluate", "--gate", gate_path, "--input", cal]), 0)
            self.assertEqual(
                cli_main(["evaluate", "--gate", gate_path, "--input", cal, "--min-coverage", "0.999"]), 2
            )
            self.assertEqual(cli_main(["check-shift", "--gate", gate_path, "--input", cal]), 0)
            self.assertEqual(cli_main(["decide", "--gate", gate_path, "--score", "2.0"]), 1)

    def test_demo_runs_clean(self):
        root = os.path.join(os.path.dirname(__file__), "..")
        proc = subprocess.run(
            [sys.executable, "-m", "conformal_gate.demo"],
            cwd=root, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("simulated", proc.stdout)
        self.assertIn("coverage=", proc.stdout)


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.cal = simulated_judge_records(400, seed=11)
        self.held = simulated_judge_records(400, seed=12)

    def test_rows_sorted_deduped_and_held_out(self):
        rows = sweep_alphas(self.cal, self.held, alphas=[0.2, 0.05, 0.2, 0.1])
        self.assertEqual([r["alpha"] for r in rows], [0.05, 0.1, 0.2])
        self.assertTrue(all(r["in_sample"] is False for r in rows))

    def test_coverage_non_increasing_as_alpha_grows(self):
        rows = sweep_alphas(self.cal, self.held)
        coverages = [r["coverage"] for r in rows]
        self.assertEqual(coverages, sorted(coverages, reverse=True))
        # marginal emitted error stays in alpha's neighbourhood on held-out data
        for r in rows:
            self.assertLessEqual(r["marginal_emitted_error"], r["alpha"] + 0.05)

    def test_in_sample_flagged_when_no_held_out(self):
        rows = sweep_alphas(self.cal, alphas=[0.1])
        self.assertTrue(rows[0]["in_sample"])

    def test_too_small_calibration_row_always_abstains(self):
        rows = sweep_alphas(score_records([(0.9, True)] * 5), self.held, alphas=[0.01])
        self.assertTrue(rows[0]["always_abstains"])
        self.assertIsNone(rows[0]["tau"])
        self.assertEqual(rows[0]["emit_rate"], 0.0)

    def test_empty_alphas_rejected(self):
        with self.assertRaises(ValueError):
            sweep_alphas(self.cal, self.held, alphas=[])

    def test_cli_sweep_exit_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal = os.path.join(tmp, "cal.jsonl")
            held = os.path.join(tmp, "held.jsonl")
            for path, records in ((cal, self.cal), (held, self.held)):
                with open(path, "w", encoding="utf-8") as fh:
                    for record in records:
                        fh.write(json.dumps(record) + "\n")
            self.assertEqual(
                cli_main(["sweep", "--calibration", cal, "--input", held, "--alphas", "0.05,0.1"]), 0
            )
            self.assertEqual(cli_main(["sweep", "--calibration", cal, "--json"]), 0)


class CsvTests(unittest.TestCase):
    def load(self, text, name="records.csv"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return load_records(path)

    def test_score_mode_variants_and_unlabelled(self):
        records = self.load(
            "id,score,correct\n1,0.93,TRUE\n2,0.61,false\n3,0.5,1\n4,0.4,0\n5,0.97,\n"
        )
        self.assertEqual(
            records,
            [
                {"score": 0.93, "correct": True},
                {"score": 0.61, "correct": False},
                {"score": 0.5, "correct": True},
                {"score": 0.4, "correct": False},
                {"score": 0.97},
            ],
        )
        gate = calibrate(records[:4] * 30, alpha=0.1)
        self.assertEqual(gate.decide_record(records[4])["decision"], "emit")

    def test_probs_mode(self):
        records = self.load("label,p_A,p_B\nA,0.7,0.3\nB,0.2,0.8\n,0.6,0.4\n")
        self.assertEqual(records[0], {"probs": {"A": 0.7, "B": 0.3}, "label": "A"})
        self.assertEqual(records[2], {"probs": {"A": 0.6, "B": 0.4}})
        gate = calibrate(records[:2] * 30, alpha=0.1)
        self.assertEqual(gate.mode, "probs")

    def test_malformed_rows_raise_with_line_number(self):
        for text, line in (
            ("score,correct\n0.9,true\nbanana,true\n", "line 3"),
            ("score,correct\n0.9,yes\n", "line 2"),
            ("score,correct\n1.4,true\n", "line 2"),
            ("score,correct\n0.9\n", "line 2"),
            ("score,correct\n0.9,true,extra\n", "line 2"),
            ("label,p_A,p_B\nC,0.5,0.5\n", "line 2"),
            ("label,p_A,p_B\nA,-0.1,1.1\n", "line 2"),
            ("label,p_A,p_B\nA,0,0\n", "line 2"),
        ):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, line):
                    self.load(text)

    def test_bad_headers_raise(self):
        for text in (
            "foo,bar\n1,2\n",
            "score,p_A\n0.9,0.1\n",
            "score,score\n0.9,0.8\n",
            "label,p_\nA,1\n",
        ):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "line 1"):
                    self.load(text)

    def test_header_only_and_bom(self):
        self.assertEqual(self.load("score,correct\n"), [])
        self.assertEqual(
            self.load("\ufeffscore,correct\n0.9,true\n"), [{"score": 0.9, "correct": True}]
        )

    def test_cli_calibrate_from_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal = os.path.join(tmp, "cal.csv")
            gate_path = os.path.join(tmp, "gate.json")
            with open(cal, "w", encoding="utf-8") as fh:
                fh.write("score,correct\n" + "0.95,true\n0.55,false\n" * 50)
            self.assertEqual(
                cli_main(["calibrate", cal, "--alpha", "0.1", "--out", gate_path]), 0
            )
            self.assertTrue(os.path.exists(gate_path))


class BatchDecideTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        cal = os.path.join(self.tmp.name, "cal.jsonl")
        self.gate_path = os.path.join(self.tmp.name, "gate.json")
        with open(cal, "w", encoding="utf-8") as fh:
            for _ in range(50):
                fh.write(json.dumps({"score": 0.95, "correct": True}) + "\n")
                fh.write(json.dumps({"score": 0.55, "correct": False}) + "\n")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                cli_main(["calibrate", cal, "--alpha", "0.1", "--out", self.gate_path]), 0
            )

    def batch(self, name, text):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli_main(["decide", "--gate", self.gate_path, "--input", path])
        return code, out.getvalue(), err.getvalue()

    def test_all_emit_exit_zero_jsonl(self):
        code, out, err = self.batch("in.jsonl", '{"score": 0.99}\n{"score": 0.98}\n')
        self.assertEqual(code, 0)
        decisions = [json.loads(line) for line in out.splitlines()]
        self.assertEqual([d["decision"] for d in decisions], ["emit", "emit"])
        self.assertEqual(err, "decide: 2 records, 2 emit, 0 abstain\n")

    def test_any_abstain_exit_two(self):
        code, out, err = self.batch("in.jsonl", '{"score": 0.99}\n{"score": 0.5}\n')
        self.assertEqual(code, 2)
        decisions = [json.loads(line) for line in out.splitlines()]
        self.assertEqual([d["decision"] for d in decisions], ["emit", "abstain"])
        self.assertEqual(err, "decide: 2 records, 1 emit, 1 abstain\n")

    def test_csv_input(self):
        code, out, err = self.batch("in.csv", "score,correct\n0.99,\n0.5,\n")
        self.assertEqual(code, 2)
        self.assertEqual(len(out.splitlines()), 2)
        self.assertEqual(err, "decide: 2 records, 1 emit, 1 abstain\n")

    def test_input_error_exit_one_no_partial_stdout(self):
        # Second record is out of range: nothing may reach stdout.
        code, out, err = self.batch("in.jsonl", '{"score": 0.99}\n{"score": 2.0}\n')
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertTrue(err.startswith("error:"))
        self.assertNotIn("decide:", err)

    def test_empty_input_exit_one(self):
        code, out, err = self.batch("in.jsonl", "")
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertTrue(err.startswith("error:"))
        self.assertNotIn("decide:", err)

    def stdin_batch(self, text):
        out, err = io.StringIO(), io.StringIO()
        with unittest.mock.patch.object(sys, "stdin", io.StringIO(text)):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli_main(["decide", "--gate", self.gate_path, "--input", "-"])
        return code, out.getvalue(), err.getvalue()

    def test_stdin_jsonl_batch(self):
        code, out, err = self.stdin_batch('{"score": 0.99}\n{"score": 0.5}\n')
        self.assertEqual(code, 2)
        decisions = [json.loads(line) for line in out.splitlines()]
        self.assertEqual([d["decision"] for d in decisions], ["emit", "abstain"])
        self.assertEqual(err, "decide: 2 records, 1 emit, 1 abstain\n")

    def test_stdin_csv_batch_sniffed(self):
        code, out, err = self.stdin_batch("score,correct\n0.99,\n0.98,\n")
        self.assertEqual(code, 0)
        self.assertEqual(len(out.splitlines()), 2)
        self.assertEqual(err, "decide: 2 records, 2 emit, 0 abstain\n")

    def test_stdin_json_array_and_empty(self):
        with unittest.mock.patch.object(sys, "stdin", io.StringIO('[{"score": 0.9}]')):
            self.assertEqual(load_records("-"), [{"score": 0.9}])
        code, out, err = self.stdin_batch("")
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertTrue(err.startswith("error:"))
        self.assertNotIn("decide:", err)


def skewed_label_records(n_a=950, n_b=50):
    # A is the easy majority (p=0.95, always right); B is the hard
    # minority the model puts second (p=0.4, always the true label).
    # Marginal coverage at alpha=0.1 looks fine while B is never covered.
    return (
        [{"probs": {"A": 0.95, "B": 0.05}, "label": "A"}] * n_a
        + [{"probs": {"A": 0.6, "B": 0.4}, "label": "B"}] * n_b
    )


class MondrianTests(unittest.TestCase):
    def test_marginal_gate_hides_undercovered_label(self):
        gate = calibrate(skewed_label_records(), alpha=0.1)
        stats = gate.evaluate(skewed_label_records())
        self.assertGreaterEqual(stats["coverage"], 0.9)
        self.assertEqual(stats["per_label"]["B"]["coverage"], 0.0)
        self.assertEqual(stats["per_label"]["A"]["coverage"], 1.0)

    def test_class_conditional_fixes_undercovered_label(self):
        gate = calibrate(skewed_label_records(), alpha=0.1, class_conditional=True)
        self.assertTrue(gate.class_conditional)
        self.assertEqual(gate.per_label_n, {"A": 950, "B": 50})
        held_out = skewed_label_records(190, 10)
        stats = gate.evaluate(held_out)
        self.assertEqual(stats["per_label"]["B"]["coverage"], 1.0)
        self.assertEqual(stats["per_label"]["A"]["coverage"], 1.0)
        decision = gate.decide_record({"probs": {"A": 0.6, "B": 0.4}})
        self.assertEqual(decision["decision"], "emit")
        self.assertEqual(decision["emitted_label"], "B")
        self.assertTrue(decision["class_conditional"])
        self.assertIn("B", decision["per_label_tau"])

    def test_small_per_label_n_warns_and_never_rules_label_out(self):
        records = skewed_label_records(200, 3)  # B: n=3 < 9 needed at alpha=0.1
        gate = calibrate(records, alpha=0.1, class_conditional=True)
        self.assertTrue(math.isinf(gate.per_label_qhat["B"]))
        self.assertTrue(any("'B'" in w and "too small" in w for w in gate.warnings))
        # B can never be ruled out, so even a confident A abstains.
        decision = gate.decide_record({"probs": {"A": 0.99, "B": 0.01}})
        self.assertEqual(decision["decision"], "abstain")
        self.assertIn("B", decision["prediction_set"])

    def test_label_never_true_in_calibration_abstains(self):
        records = [{"probs": {"A": 0.95, "B": 0.05}, "label": "A"}] * 200
        gate = calibrate(records, alpha=0.1, class_conditional=True)
        self.assertEqual(gate.per_label_n["B"], 0)
        self.assertTrue(math.isinf(gate.per_label_qhat["B"]))
        self.assertEqual(
            gate.decide_record({"probs": {"A": 0.99, "B": 0.01}})["decision"], "abstain"
        )

    def test_score_mode_rejected(self):
        with self.assertRaises(ValueError):
            calibrate(score_records([(0.99, True)] * 50), class_conditional=True)

    def test_gate_json_round_trip_and_old_format_still_loads(self):
        gate = calibrate(skewed_label_records(200, 3), alpha=0.1, class_conditional=True)
        data = json.loads(json.dumps(gate.to_dict()))
        self.assertEqual(data["format"], "conformal-gate/2")
        self.assertIsNone(data["per_label_qhat"]["B"])  # infinite qhat serialises as null
        clone = Gate.from_dict(data)
        self.assertTrue(clone.class_conditional)
        self.assertTrue(math.isinf(clone.per_label_qhat["B"]))
        self.assertEqual(clone.per_label_n, gate.per_label_n)
        # A pre-Mondrian /1 gate (no class-conditional fields) still loads.
        old = calibrate(skewed_label_records(), alpha=0.1).to_dict()
        self.assertEqual(old["format"], "conformal-gate/1")
        for key in ("class_conditional", "per_label_qhat", "per_label_n"):
            old.pop(key)
        loaded = Gate.from_dict(json.loads(json.dumps(old)))
        self.assertFalse(loaded.class_conditional)
        self.assertEqual(loaded.decide_record({"probs": {"A": 0.99, "B": 0.01}})["decision"], "emit")

    def test_cli_class_conditional_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal = os.path.join(tmp, "cal.jsonl")
            gate_path = os.path.join(tmp, "gate.json")
            with open(cal, "w", encoding="utf-8") as fh:
                for record in skewed_label_records(190, 50):
                    fh.write(json.dumps(record) + "\n")
            with contextlib.redirect_stdout(io.StringIO()):
                code = cli_main(
                    ["calibrate", cal, "--alpha", "0.1", "--class-conditional", "--out", gate_path]
                )
            self.assertEqual(code, 0)
            gate = Gate.load(gate_path)
            self.assertTrue(gate.class_conditional)
            self.assertEqual(gate.decide_record({"probs": {"A": 0.6, "B": 0.4}})["emitted_label"], "B")

    def _write_skewed(self, tmp, class_conditional=False):
        cal = os.path.join(tmp, "cal.jsonl")
        gate_path = os.path.join(tmp, "gate.json")
        with open(cal, "w", encoding="utf-8") as fh:
            for record in skewed_label_records():
                fh.write(json.dumps(record) + "\n")
        argv = ["calibrate", cal, "--alpha", "0.1", "--out", gate_path]
        if class_conditional:
            argv.append("--class-conditional")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli_main(argv), 0)
        return cal, gate_path

    def test_cli_min_per_label_coverage_names_undercovered_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal, gate_path = self._write_skewed(tmp)
            # Marginal coverage passes while label B sits at 0%: the
            # per-label gate is the one that has to catch it, naming
            # the label and its n.
            stderr = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                code = cli_main(
                    [
                        "evaluate", "--gate", gate_path, "--input", cal,
                        "--min-coverage", "0.9", "--min-per-label-coverage", "0.9",
                    ]
                )
            self.assertEqual(code, 2)
            self.assertIn("label 'B' coverage 0.0 < 0.9 (n=50)", stderr.getvalue())
            self.assertNotIn("label 'A'", stderr.getvalue())

    def test_cli_min_per_label_coverage_passes_and_no_flag_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal, gate_path = self._write_skewed(tmp, class_conditional=True)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli_main(
                        ["evaluate", "--gate", gate_path, "--input", cal,
                         "--min-per-label-coverage", "0.9"]
                    ),
                    0,
                )
            # No flag = previous behaviour, even on a marginal gate
            # whose minority label is never covered.
            cal, gate_path = self._write_skewed(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli_main(["evaluate", "--gate", gate_path, "--input", cal]), 0
                )


if __name__ == "__main__":
    unittest.main()
