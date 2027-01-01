import contextlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from conformal_gate import Gate, calibrate, conformal_quantile, load_records, sweep_alphas  # noqa: E402
from conformal_gate import __version__  # noqa: E402
from conformal_gate.cli import main as cli_main  # noqa: E402
from conformal_gate.core import normalize_record  # noqa: E402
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
        with self.assertRaisesRegex(ValueError, "calibration set is empty"):
            conformal_quantile([], 0.1)

    def test_invalid_nonconformity_scores_rejected(self):
        bad_values = (
            math.nan,
            math.inf,
            -math.inf,
            "a",
            None,
            True,
            False,
            -0.5,
            2.0,
        )
        for bad in bad_values:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as ctx:
                    conformal_quantile([bad] * 20, 0.1)
                msg = str(ctx.exception)
                self.assertIn("nonconformity scores must be finite and in [0, 1]", msg)
                self.assertIn(repr(bad), msg)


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

    def test_unnormalised_finite_scores_round_trip(self):
        record = {"probs": {1: 3, "B": 1}, "label": 1}
        self.assertEqual(
            normalize_record(record), ("probs", {"1": 0.75, "B": 0.25}, "1")
        )
        gate = calibrate([record] * 20)
        self.assertEqual(gate.qhat, 0.25)
        self.assertEqual(Gate.from_dict(gate.to_dict()).to_dict(), gate.to_dict())

    def test_overflowing_probs_sum_round_trips(self):
        record = {"probs": {"A": 1e308, "B": 1e308}, "label": "A"}
        self.assertEqual(normalize_record(record)[1], {"A": 0.5, "B": 0.5})
        gate = calibrate([record] * 20)
        self.assertEqual(gate.qhat, 0.5)
        data = json.loads(json.dumps(gate.to_dict(), allow_nan=False))
        self.assertEqual(Gate.from_dict(data).to_dict(), gate.to_dict())

    def test_overflowing_probs_sum_preserves_ratios_and_zero(self):
        scores = {"A": 5e307, "B": 1e308, "C": 5e307, "D": 0.0}
        _, probs, _ = normalize_record({"probs": scores}, require_label=False)
        self.assertEqual(probs, {"A": 0.25, "B": 0.5, "C": 0.25, "D": 0.0})

    def test_finite_probs_sum_keeps_direct_division(self):
        # Scaling by the maximum first would round 1/6 differently.
        record = {"probs": {"A": 1, "B": 5}, "label": "A"}
        self.assertEqual(normalize_record(record)[1], {"A": 1 / 6, "B": 5 / 6})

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

    def test_non_finite_probs_rejected(self):
        for value in (math.inf, -math.inf, math.nan):
            record = {"probs": {"A": value, "B": 0.1}, "label": "A"}
            for func, arg in ((normalize_record, record), (calibrate, [record] * 20)):
                with self.subTest(value=value, func=func.__name__):
                    with self.assertRaises(ValueError) as ctx:
                        func(arg)
                    self.assertIn("'A'", str(ctx.exception))
                    self.assertIn(repr(value), str(ctx.exception))

    def test_probs_keys_colliding_after_string_conversion_rejected(self):
        record = {"probs": {1: 0.5, "1": 0.5}, "label": "1"}
        with self.assertRaisesRegex(ValueError, "'1'"):
            normalize_record(record)
        with self.assertRaisesRegex(ValueError, "'1'"):
            calibrate([record] * 20)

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


class CheckShiftThresholdCliTests(unittest.TestCase):
    def run_check_shift(self, records, *flags):
        with tempfile.TemporaryDirectory() as tmp:
            gate_path = os.path.join(tmp, "gate.json")
            input_path = os.path.join(tmp, "live.jsonl")
            calibrate(simulated_judge_records(400, seed=7), alpha=0.1).save(gate_path)
            with open(input_path, "w") as fh:
                for record in records:
                    fh.write(json.dumps(record) + "\n")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli_main(
                    ["check-shift", "--gate", gate_path, "--input", input_path, "--json", *flags]
                )
            return code, out.getvalue(), err.getvalue()

    def test_looser_thresholds_suppress_default_warning(self):
        shifted = simulated_judge_records(300, seed=42, a=2.0, b=5.0)
        code, out, _ = self.run_check_shift(shifted)
        self.assertEqual(code, 2)
        payload = json.loads(out)
        self.assertTrue(payload["warning"])
        self.assertEqual(payload["ks_threshold"], 0.2)
        self.assertEqual(payload["mean_shift_threshold"], 0.15)

        code, out, _ = self.run_check_shift(
            shifted, "--ks-threshold", "1", "--mean-shift-threshold", "1"
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertFalse(payload["warning"])
        self.assertEqual(payload["ks_threshold"], 1.0)
        self.assertEqual(payload["mean_shift_threshold"], 1.0)

    def test_invalid_thresholds_are_usage_errors(self):
        records = simulated_judge_records(50, seed=42)
        for flag in ("--ks-threshold", "--mean-shift-threshold"):
            for bad in ("-0.1", "1.1", "nan", "inf", "-inf"):
                with self.subTest(flag=flag, bad=bad):
                    code, out, err = self.run_check_shift(records, f"{flag}={bad}")
                    self.assertEqual(code, 1)
                    self.assertEqual(out, "")
                    self.assertIn(flag, err)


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

    def test_version_exits_without_a_gate_or_subcommand(self):
        root = os.path.join(os.path.dirname(__file__), "..")
        proc = subprocess.run(
            [sys.executable, "-m", "conformal_gate", "--version"],
            cwd=root, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, f"conformal-gate {__version__}\n")
        self.assertEqual(proc.stderr, "")

    def test_demo_runs_clean(self):
        root = os.path.join(os.path.dirname(__file__), "..")
        proc = subprocess.run(
            [sys.executable, "-m", "conformal_gate.demo"],
            cwd=root, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("simulated", proc.stdout)
        self.assertIn("coverage=", proc.stdout)



class SelectiveErrorGateTests(unittest.TestCase):
    def evaluate(self, calibration, heldout, *flags):
        with tempfile.TemporaryDirectory() as tmp:
            gate_path = os.path.join(tmp, "gate.json")
            input_path = os.path.join(tmp, "heldout.json")
            calibrate(calibration).save(gate_path)

            with open(input_path, "w", encoding="utf-8") as fh:
                json.dump(heldout, fh)

            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli_main([
                    "evaluate", "--gate", gate_path,
                    "--input", input_path, "--json", *flags,
                ])
            return code, json.loads(out.getvalue()), err.getvalue()

    def test_all_abstain_fails_selective_error_gate(self):
        code, stats, err = self.evaluate(
            score_records([(0.99, True)]),
            score_records([(0.95, True), (0.50, False)]),
            "--max-selective-error", "0.15",
        )
        self.assertEqual(code, 2)
        self.assertIsNone(stats["selective_error"])
        self.assertEqual(stats["emit_rate"], 0.0)
        self.assertIn(
            "FAIL: selective_error undefined (0 emitted of 2)", err
        )

    def test_all_abstain_without_threshold(self):
        code, stats, err = self.evaluate(
            score_records([(0.99, True)]),
            score_records([(0.95, True), (0.50, False)]),
        )
        self.assertEqual(code, 0)
        self.assertIsNone(stats["selective_error"])
        self.assertEqual(err, "")

    def test_defined_selective_error_thresholds(self):
        calibration = score_records([(0.9, True)] * 20)
        heldout = score_records([(0.99, True), (0.99, False)])
        for threshold, expected in (
            ("0.6", 0), ("0.5", 0), ("0.4", 2)
        ):
            with self.subTest(threshold=threshold):
                code, stats, err = self.evaluate(
                    calibration, heldout,
                    "--max-selective-error", threshold,
                )
                self.assertEqual(stats["selective_error"], 0.5)
                self.assertEqual(code, expected)
                if expected == 2:
                    self.assertIn("FAIL: selective_error", err)
                else:
                    self.assertEqual(err, "")

    def test_multiple_gate_failures_reported(self):
        code, stats, err = self.evaluate(
            score_records([(0.9, True)] * 20),
            score_records([(0.5, True), (0.5, False)]),
            "--min-coverage", "0.9",
            "--max-selective-error", "0.15",
        )
        self.assertEqual(code, 2)
        self.assertIn("FAIL: coverage", err)
        self.assertIn(
            "FAIL: selective_error undefined (0 emitted of 2)", err
        )

class EmitRateGateTests(unittest.TestCase):
    def evaluate(self, *flags):
        with tempfile.TemporaryDirectory() as tmp:
            gate_path = os.path.join(tmp, "gate.json")
            input_path = os.path.join(tmp, "heldout.json")
            calibrate(score_records([(0.9, True)] * 20)).save(gate_path)
            with open(input_path, "w", encoding="utf-8") as fh:
                json.dump(score_records([(0.99, True), (0.5, False)]), fh)
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli_main([
                    "evaluate", "--gate", gate_path,
                    "--input", input_path, "--json", *flags,
                ])
            return code, out.getvalue(), err.getvalue()

    def test_passes_at_and_above_threshold(self):
        for rate in ("0.5", "0.4", "0"):
            with self.subTest(rate=rate):
                code, out, err = self.evaluate("--min-emit-rate", rate)
                self.assertEqual(code, 0)
                self.assertEqual(json.loads(out)["emit_rate"], 0.5)
                self.assertEqual(err, "")

    def test_fails_below_threshold(self):
        code, out, err = self.evaluate("--min-emit-rate", "0.6")
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["emit_rate"], 0.5)
        self.assertIn("FAIL: emit_rate 0.5 < 0.6", err)

    def test_combined_failures_reported_together(self):
        code, out, err = self.evaluate(
            "--min-coverage", "0.9", "--min-emit-rate", "0.6"
        )
        self.assertEqual(code, 2)
        self.assertIn("FAIL: coverage", err)
        self.assertIn("FAIL: emit_rate 0.5 < 0.6", err)

    def test_invalid_rate_is_usage_error(self):
        for rate in ("-0.1", "1.1", "nan", "inf"):
            with self.subTest(rate=rate):
                code, out, err = self.evaluate("--min-emit-rate", rate)
                self.assertEqual(code, 1)
                self.assertEqual(out, "")
                self.assertIn("--min-emit-rate must be in [0, 1]", err)

    def test_invalid_thresholds_are_usage_errors(self):
        # nan is the dangerous case: coverage < nan is False, so an
        # unvalidated --min-coverage nan would pass CI silently.
        for flag in (
            "--min-coverage",
            "--min-per-label-coverage",
            "--max-selective-error",
        ):
            for rate in ("-0.1", "1.1", "nan", "inf"):
                with self.subTest(flag=flag, rate=rate):
                    code, out, err = self.evaluate(flag, rate)
                    self.assertEqual(code, 1)
                    self.assertEqual(out, "")
                    self.assertIn(f"{flag} must be in [0, 1]", err)

    def test_threshold_boundaries_accepted(self):
        for flag in (
            "--min-coverage",
            "--min-per-label-coverage",
            "--max-selective-error",
            "--min-emit-rate",
        ):
            for rate in ("0", "1"):
                with self.subTest(flag=flag, rate=rate):
                    code, out, err = self.evaluate(flag, rate)
                    # Accepted: pass (0) or gate failure (2), never a
                    # usage error, and stats still print.
                    self.assertIn(code, (0, 2))
                    self.assertIn("coverage", json.loads(out))
                    self.assertNotIn("must be in [0, 1]", err)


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

    def test_weighted_equal_weights_reproduce_unweighted_curve(self):
        cal = [dict(r, weight=1) for r in self.cal]
        held = [dict(r, weight=1) for r in self.held]
        plain = sweep_alphas(self.cal, self.held, alphas=[0.05, 0.1, 0.2])
        weighted = sweep_alphas(cal, held, alphas=[0.05, 0.1, 0.2], weighted=True)
        for p, w in zip(plain, weighted):
            self.assertEqual(w["coverage"], p["coverage"])
            self.assertEqual(w["emit_rate"], p["emit_rate"])
            self.assertEqual(w["selective_error"], p["selective_error"])
            # No single tau exists for a weighted gate; never fake one.
            self.assertIsNone(w["tau"])
            self.assertIsNone(w["always_abstains"])
            self.assertTrue(w["weighted"])
            self.assertFalse(p["weighted"])

    def test_weighted_shift_moves_curve_toward_hard_examples(self):
        # One hard calibration record in a hundred: unweighted alpha=0.1
        # ignores it (tau=0.99, held-out 0.9 abstains uncovered); giving
        # it the target-distribution weight it represents pulls the
        # threshold down to it, so the same held-out record emits.
        cal = [{"score": 0.99, "correct": True, "weight": 1}] * 99 + [
            {"score": 0.5, "correct": True, "weight": 1000}
        ]
        held = [{"score": 0.9, "correct": True, "weight": 1}] * 10
        plain = sweep_alphas(cal, held, alphas=[0.1])[0]
        weighted = sweep_alphas(cal, held, alphas=[0.1], weighted=True)[0]
        self.assertEqual((plain["coverage"], plain["emit_rate"]), (0.0, 0.0))
        self.assertEqual((weighted["coverage"], weighted["emit_rate"]), (1.0, 1.0))

    def test_weighted_sweep_rejections(self):
        cal = [dict(r, weight=1) for r in self.cal]
        held = [dict(r, weight=1) for r in self.held]
        with self.assertRaisesRegex(ValueError, "held-out"):
            sweep_alphas(cal, weighted=True)  # in-sample weighted is not evidence
        with self.assertRaisesRegex(ValueError, "weight on every evaluation"):
            sweep_alphas(cal, self.held, weighted=True)
        with self.assertRaisesRegex(ValueError, "weight on every record"):
            sweep_alphas(self.cal, held, weighted=True)
        with self.assertRaisesRegex(ValueError, "marginal only"):
            sweep_alphas(cal, held, weighted=True, class_conditional=True)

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

    def test_cli_sweep_both_stdin_is_usage_error(self):
        stdin = io.StringIO('{"score": 0.9, "correct": true}\n')
        out, err = io.StringIO(), io.StringIO()
        with unittest.mock.patch.object(sys, "stdin", stdin):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli_main(["sweep", "--calibration", "-", "--input", "-"])
        self.assertEqual(code, 1)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("cannot both read from stdin", err.getvalue())
        # Detected before reading: stdin is untouched.
        self.assertEqual(stdin.tell(), 0)

    def test_cli_sweep_single_stdin_forms(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for name, records in (("cal", self.cal), ("held", self.held)):
                path = os.path.join(tmp, f"{name}.jsonl")
                with open(path, "w", encoding="utf-8") as fh:
                    for record in records:
                        fh.write(json.dumps(record) + "\n")
                paths[name] = path
            cal_text = "".join(json.dumps(r) + "\n" for r in self.cal)
            held_text = "".join(json.dumps(r) + "\n" for r in self.held)
            for argv, text in (
                (["sweep", "--calibration", "-", "--input", paths["held"]], cal_text),
                (["sweep", "--calibration", paths["cal"], "--input", "-"], held_text),
            ):
                out = io.StringIO()
                with unittest.mock.patch.object(sys, "stdin", io.StringIO(text)):
                    with contextlib.redirect_stdout(out):
                        code = cli_main(argv + ["--alphas", "0.1", "--json"])
                self.assertEqual(code, 0)
                self.assertEqual(len(json.loads(out.getvalue())), 1)

    def test_cli_weighted_sweep(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal = os.path.join(tmp, "cal.jsonl")
            held = os.path.join(tmp, "held.jsonl")
            for path, records in ((cal, self.cal), (held, self.held)):
                with open(path, "w", encoding="utf-8") as fh:
                    for record in records:
                        fh.write(json.dumps(dict(record, weight=1)) + "\n")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = cli_main(
                    ["sweep", "--calibration", cal, "--input", held,
                     "--weighted", "--alphas", "0.1", "--json"]
                )
            self.assertEqual(code, 0)
            rows = json.loads(out.getvalue())
            self.assertTrue(rows[0]["weighted"])
            self.assertIsNone(rows[0]["tau"])
            # Weighted without held-out input is a usage error, no stdout rows.
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                code = cli_main(["sweep", "--calibration", cal, "--weighted"])
            self.assertEqual(code, 1)
            self.assertEqual(out.getvalue(), "")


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
        # Second record is out of range: nothing may reach stdout,
        # and no summary may claim counts for a failed batch.
        code, out, err = self.batch("in.jsonl", '{"score": 0.99}\n{"score": 2.0}\n')
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertNotIn("decide:", err)

    def test_empty_input_exit_one(self):
        code, out, err = self.batch("in.jsonl", "")
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertNotIn("decide:", err)

    def stdin_batch(self, text):
        out = io.StringIO()
        with unittest.mock.patch.object(sys, "stdin", io.StringIO(text)):
            with contextlib.redirect_stdout(out):
                code = cli_main(["decide", "--gate", self.gate_path, "--input", "-"])
        return code, out.getvalue()

    def test_stdin_jsonl_batch(self):
        code, out = self.stdin_batch('{"score": 0.99}\n{"score": 0.5}\n')
        self.assertEqual(code, 2)
        decisions = [json.loads(line) for line in out.splitlines()]
        self.assertEqual([d["decision"] for d in decisions], ["emit", "abstain"])

    def test_stdin_csv_batch_sniffed(self):
        code, out = self.stdin_batch("score,correct\n0.99,\n0.98,\n")
        self.assertEqual(code, 0)
        self.assertEqual(len(out.splitlines()), 2)

    def test_stdin_json_array_and_empty(self):
        with unittest.mock.patch.object(sys, "stdin", io.StringIO('[{"score": 0.9}]')):
            self.assertEqual(load_records("-"), [{"score": 0.9}])
        code, out = self.stdin_batch("")
        self.assertEqual(code, 1)
        self.assertEqual(out, "")

    def gate_text(self):
        with open(self.gate_path, encoding="utf-8") as fh:
            return fh.read()

    def test_gate_from_stdin(self):
        out = io.StringIO()
        with unittest.mock.patch.object(sys, "stdin", io.StringIO(self.gate_text())):
            with contextlib.redirect_stdout(out):
                code = cli_main(["decide", "--gate", "-", "--score", "0.99"])
        self.assertEqual(code, 0)
        self.assertIn("emit", out.getvalue())

    def test_gate_and_input_both_stdin_is_usage_error(self):
        stdin = io.StringIO(self.gate_text())
        out, err = io.StringIO(), io.StringIO()
        with unittest.mock.patch.object(sys, "stdin", stdin):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli_main(["decide", "--gate", "-", "--input", "-"])
        self.assertEqual(code, 1)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("cannot both read from stdin", err.getvalue())
        # Detected before reading: stdin is untouched.
        self.assertEqual(stdin.tell(), 0)

    def test_gate_stdin_invalid_json_exit_one(self):
        out, err = io.StringIO(), io.StringIO()
        with unittest.mock.patch.object(sys, "stdin", io.StringIO("not json")):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli_main(["decide", "--gate", "-", "--score", "0.99"])
        self.assertEqual(code, 1)
        self.assertEqual(out.getvalue(), "")

    def test_gate_save_stdout_round_trips_through_load_stdin(self):
        gate = Gate.load(self.gate_path)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            gate.save("-")
        with unittest.mock.patch.object(sys, "stdin", io.StringIO(out.getvalue())):
            loaded = Gate.load("-")
        self.assertEqual(loaded.to_dict(), gate.to_dict())

    def test_cli_calibrate_out_dash_stdout_is_one_gate_json(self):
        cal = os.path.join(self.tmp.name, "cal.jsonl")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli_main(["calibrate", cal, "--alpha", "0.1", "--out", "-"])
        self.assertEqual(code, 0)
        # stdout parses as exactly one gate JSON document...
        gate = Gate.from_dict(json.loads(out.getvalue()))
        self.assertEqual(gate.to_dict(), Gate.load(self.gate_path).to_dict())
        # ...and the stats payload went to stderr instead.
        self.assertIn("calibration_stats_in_sample", json.loads(err.getvalue()))
        # No file literally named "-" was created.
        self.assertFalse(os.path.exists(os.path.join(os.getcwd(), "-")))

    def test_cli_calibrate_out_file_unchanged(self):
        cal = os.path.join(self.tmp.name, "cal.jsonl")
        out_path = os.path.join(self.tmp.name, "gate2.json")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli_main(["calibrate", cal, "--alpha", "0.1", "--out", out_path])
        self.assertEqual(code, 0)
        self.assertEqual(err.getvalue(), "")
        self.assertIn("calibration_stats_in_sample", json.loads(out.getvalue()))
        self.assertEqual(Gate.load(out_path).to_dict(), Gate.load(self.gate_path).to_dict())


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


class InspectCliTests(unittest.TestCase):
    def _run(self, argv, stdin_text=None):
        out, err = io.StringIO(), io.StringIO()
        stdin = io.StringIO(stdin_text) if stdin_text is not None else io.StringIO()
        with unittest.mock.patch.object(sys, "stdin", stdin):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli_main(argv)
        return code, out.getvalue(), err.getvalue()

    def _write_gate(self, tmp, gate):
        path = os.path.join(tmp, "gate.json")
        gate.save(path)
        return path

    def test_inspect_score_gate_human_and_json(self):
        gate = calibrate(simulated_judge_records(400, seed=7), alpha=0.1)
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_gate(tmp, gate)
            code, out, err = self._run(["inspect", "--gate", path])
            self.assertEqual((code, err), (0, ""))
            self.assertIn("mode: score", out)
            self.assertIn("alpha: 0.1", out)
            self.assertIn(f"tau: {round(gate.tau, 6)}", out)
            self.assertIn("n_calibration: 400", out)
            self.assertIn("weighted: False", out)
            code, out, err = self._run(["inspect", "--gate", path, "--json"])
            self.assertEqual((code, err), (0, ""))
            payload = json.loads(out)
            self.assertEqual(payload["mode"], "score")
            self.assertEqual(payload["alpha"], 0.1)
            self.assertEqual(payload["tau"], round(gate.tau, 6))
            self.assertEqual(payload["n_calibration"], 400)
            self.assertEqual(payload["weighted"], False)
            self.assertEqual(payload["class_conditional"], False)
            self.assertEqual(payload["warnings"], gate.warnings)
            self.assertNotIn("per_label_tau", payload)

    def test_inspect_mondrian_gate_shows_per_label_tau(self):
        records = [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 100 + [
            {"probs": {"A": 0.2, "B": 0.8}, "label": "B"}
        ] * 100
        gate = calibrate(records, alpha=0.1, class_conditional=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_gate(tmp, gate)
            code, out, err = self._run(["inspect", "--gate", path, "--json"])
            self.assertEqual((code, err), (0, ""))
            payload = json.loads(out)
            self.assertEqual(payload["mode"], "probs")
            self.assertEqual(payload["class_conditional"], True)
            self.assertEqual(payload["per_label_tau"], gate.per_label_tau())
            self.assertEqual(payload["per_label_n"], {"A": 100, "B": 100})
            code, out, err = self._run(["inspect", "--gate", path])
            self.assertEqual(code, 0)
            self.assertIn("per_label_tau:", out)

    def test_inspect_gate_from_stdin(self):
        gate = calibrate(simulated_judge_records(400, seed=7), alpha=0.1)
        code, out, err = self._run(
            ["inspect", "--gate", "-", "--json"], stdin_text=json.dumps(gate.to_dict())
        )
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out)["n_calibration"], 400)

    def test_inspect_weighted_gate_has_no_fixed_tau(self):
        records = [{"score": i / 20, "correct": True, "weight": 1} for i in range(1, 20)]
        gate = calibrate(records, weighted=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_gate(tmp, gate)
            code, out, err = self._run(["inspect", "--gate", path, "--json"])
            self.assertEqual((code, err), (0, ""))
            payload = json.loads(out)
            self.assertEqual(payload["weighted"], True)
            self.assertIsNone(payload["tau"])
            self.assertIn("test-point weight", payload["tau_note"])

    def test_inspect_invalid_gate_exits_1_empty_stdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "gate.json")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write('{"format": "nope"}')
            code, out, err = self._run(["inspect", "--gate", path])
            self.assertEqual(code, 1)
            self.assertEqual(out, "")
            self.assertIn("error:", err)


class GateValidationTests(unittest.TestCase):
    def _valid(self):
        return json.loads(json.dumps(calibrate(simulated_judge_records(200, seed=3), alpha=0.1).to_dict()))

    def _cli(self, argv, gate_data):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "gate.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(gate_data, fh)
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli_main([argv[0], "--gate", path] + argv[1:])
        return code, out.getvalue(), err.getvalue()

    def test_missing_field_names_it(self):
        with self.assertRaisesRegex(ValueError, "'alpha'"):
            Gate.from_dict({"format": "conformal-gate/1"})
        for key in ("n_calibration", "qhat", "mode", "labels",
                    "calibration_top_prob_mean", "calibration_top_prob_quantiles"):
            data = self._valid()
            data.pop(key)
            with self.assertRaisesRegex(ValueError, repr(key)):
                Gate.from_dict(data)

    def test_mistyped_fields_rejected(self):
        cases = {
            "alpha": ["x", 0, 1, 1.5, True, None],
            "n_calibration": [-1, 1.5, "200", True],
            "qhat": ["0.9", [0.9]],
            "mode": ["scores", None],
            "labels": ["correct"],
            "calibration_top_prob_mean": ["0.5", None],
            "calibration_top_prob_quantiles": [0.5, ["0.5"]],
            "warnings": ["oops"],
            "per_label_qhat": [[]],
        }
        for key, values in cases.items():
            for value in values:
                data = self._valid()
                data[key] = value
                with self.subTest(key=key, value=value):
                    with self.assertRaisesRegex(ValueError, repr(key)):
                        Gate.from_dict(data)

    def test_bad_entry_types_rejected(self):
        cases = {
            "labels": [[1, 2], ["A", None]],
            "warnings": [[42], ["ok", True]],
            "per_label_n": [{"A": "many"}, {"A": -1}, {"A": 1.5}, {"A": True}],
        }
        for key, values in cases.items():
            for value in values:
                data = self._valid()
                data[key] = value
                with self.subTest(key=key, value=value):
                    with self.assertRaisesRegex(ValueError, repr(key)):
                        Gate.from_dict(data)

    def test_cli_bad_labels_gate_exits_1_with_empty_stdout(self):
        data = self._valid()
        data["labels"] = [1, 2]
        code, out, err = self._cli(["decide", "--score", "0.97"], data)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("'labels'", err)

    def test_duplicate_labels_rejected(self):
        # Calibration never produces duplicate labels, so a repeated
        # entry is a hand-edit error; per-label lookups would be
        # ambiguous if it loaded.
        for labels in (["A", "A"], ["A", "B", "A"]):
            data = self._valid()
            data["labels"] = labels
            with self.subTest(labels=labels):
                with self.assertRaisesRegex(ValueError, "'labels'.*duplicate.*'A'"):
                    Gate.from_dict(data)
        mondrian = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20, class_conditional=True
        ).to_dict()
        mondrian["labels"] = ["A", "A"]
        with self.assertRaisesRegex(ValueError, "'labels'.*duplicate.*'A'"):
            Gate.from_dict(mondrian)
        # Distinct labels are the safe control: they load unchanged
        # (probs mode; score mode must list correct/incorrect).
        data = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20
        ).to_dict()
        self.assertEqual(Gate.from_dict(data).labels, ["A", "B"])

    def test_empty_or_padded_labels_rejected(self):
        # calibrate never writes an empty label list or a blank/padded
        # label; either is a hand-edit, and the gate would then decide
        # against a label set that does not match its calibration.
        for labels in ([], [""], [" A"], ["A "], ["A", " "]):
            data = self._valid()
            data["labels"] = labels
            with self.subTest(labels=labels):
                with self.assertRaisesRegex(ValueError, "'labels'"):
                    Gate.from_dict(data)
        # Internal spaces are fine: they load unchanged (probs mode).
        data = calibrate(
            [{"probs": {"new york": 0.9, "boston": 0.1},
              "label": "new york"}] * 20
        ).to_dict()
        self.assertEqual(Gate.from_dict(data).labels, ["boston", "new york"])

    def test_cli_empty_labels_gate_exits_1_with_empty_stdout(self):
        data = self._valid()
        data["labels"] = []
        code, out, err = self._cli(["decide", "--score", "0.97"], data)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("'labels'", err)

    def test_score_mode_labels_must_be_correct_incorrect(self):
        # Score mode always calibrates over correct/incorrect; any
        # other list is a hand-edit and decide would emit a label the
        # gate does not list.
        for labels in (["yes", "no"], ["incorrect", "correct"],
                       ["correct"], ["correct", "incorrect", "maybe"]):
            data = self._valid()
            self.assertEqual(data["mode"], "score")
            data["labels"] = labels
            with self.subTest(labels=labels):
                with self.assertRaisesRegex(
                    ValueError, "'labels'.*'mode'.*'score'"
                ):
                    Gate.from_dict(data)
        # Controls: the score gate as written loads, and a probs-mode
        # gate listing exactly correct/incorrect loads unchanged.
        self.assertEqual(
            Gate.from_dict(self._valid()).labels, ["correct", "incorrect"]
        )
        probs = calibrate(
            [{"probs": {"correct": 0.9, "incorrect": 0.1},
              "label": "correct"}] * 20
        ).to_dict()
        self.assertEqual(probs["mode"], "probs")
        self.assertEqual(
            Gate.from_dict(probs).labels, ["correct", "incorrect"]
        )

    def test_cli_score_mode_label_mismatch_exits_1_with_empty_stdout(self):
        data = self._valid()
        data["labels"] = ["yes", "no"]
        code, out, err = self._cli(["decide", "--score", "0.99"], data)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("'labels'", err)

    def test_finite_qhat_needs_calibration_size_for_alpha(self):
        # calibrate writes an infinite (null) threshold when n is too
        # small for alpha; a finite qhat below ceil(1/alpha) - 1
        # records claims coverage the calibration set cannot back.
        data = self._valid()  # alpha=0.1, minimum n is 9
        data["calibration_stats"] = {}  # n mutations below would stale stats n
        self.assertIsNotNone(data["qhat"])
        for bad_n in (0, 8):
            data["n_calibration"] = bad_n
            with self.subTest(n_calibration=bad_n):
                with self.assertRaisesRegex(
                    ValueError, "'qhat'.*'n_calibration'.*'alpha'"
                ):
                    Gate.from_dict(data)
        # Boundary n == ceil(1/alpha) - 1 loads, and small n with a
        # null (always-abstain) qhat loads unchanged.
        data["n_calibration"] = 9
        self.assertEqual(Gate.from_dict(data).n_calibration, 9)
        data["n_calibration"] = 0
        data["qhat"] = None
        data["tau"] = None
        self.assertTrue(math.isinf(Gate.from_dict(data).qhat))
        # Mondrian mirror: finite per-label threshold, tiny per-label n.
        mondrian = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20
            + [{"probs": {"A": 0.1, "B": 0.9}, "label": "B"}] * 20,
            alpha=0.01,
            class_conditional=True,
        ).to_dict()
        mondrian["per_label_qhat"]["A"] = 0.2
        mondrian["per_label_n"] = {"A": 2, "B": 38}
        with self.assertRaisesRegex(
            ValueError, "'per_label_qhat'.*'A'.*'per_label_n'"
        ):
            Gate.from_dict(mondrian)
        mondrian["per_label_qhat"]["A"] = None
        self.assertTrue(
            math.isinf(Gate.from_dict(mondrian).per_label_qhat["A"])
        )

    def test_cli_unsupported_finite_qhat_exits_1_with_empty_stdout(self):
        data = self._valid()
        data["n_calibration"] = 0
        code, out, err = self._cli(["decide", "--score", "0.99"], data)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("'n_calibration'", err)

    def test_per_label_n_must_sum_to_n_calibration(self):
        # calibrate counts each record once under its true label, so
        # a class-conditional gate's per-label counts sum to
        # n_calibration; inflated counts could make an under-supported
        # per-label threshold look backed.
        records = (
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20
            + [{"probs": {"A": 0.1, "B": 0.9}, "label": "B"}] * 20
        )
        base = calibrate(records, class_conditional=True).to_dict()
        self.assertEqual(base["n_calibration"], 40)
        for counts in ({"A": 39, "B": 39}, {"A": 20, "B": 19}):
            data = json.loads(json.dumps(base))
            data["per_label_n"] = counts
            with self.subTest(per_label_n=counts):
                with self.assertRaisesRegex(
                    ValueError, "'per_label_n'.*'n_calibration'"
                ):
                    Gate.from_dict(data)
        # Controls: the valid /2 gate as written, and /1 and weighted
        # /3 gates (no per-label counts), load unchanged.
        self.assertEqual(Gate.from_dict(base).to_dict(), base)
        marginal = calibrate(records).to_dict()
        self.assertEqual(Gate.from_dict(marginal).to_dict(), marginal)
        weighted = calibrate(
            [dict(record, weight=1) for record in records], weighted=True
        ).to_dict()
        self.assertEqual(Gate.from_dict(weighted).to_dict(), weighted)

    def test_cli_per_label_n_sum_mismatch_exits_1_with_empty_stdout(self):
        data = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20
            + [{"probs": {"A": 0.1, "B": 0.9}, "label": "B"}] * 20,
            class_conditional=True,
        ).to_dict()
        data["per_label_n"] = {"A": 39, "B": 39}
        code, out, err = self._cli(
            ["decide", "--probs", '{"A":0.9,"B":0.1}'], data
        )
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("'per_label_n'", err)
        self.assertIn("'n_calibration'", err)

    def test_qhat_outside_unit_interval_rejected(self):
        # qhat is a quantile of 1 - p(label); outside [0, 1] the entry
        # threshold 1 - qhat admits everything (qhat > 1) or nothing
        # (qhat < 0).
        for bad in (-0.1, 1.5):
            data = self._valid()
            data["qhat"] = bad
            with self.subTest(field="qhat", bad=bad):
                with self.assertRaisesRegex(ValueError, "'qhat'.*\\[0, 1\\]"):
                    Gate.from_dict(data)
        mondrian = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20, class_conditional=True
        ).to_dict()
        for bad in (-0.1, 1.5):
            mondrian["per_label_qhat"]["A"] = bad
            with self.subTest(field="per_label_qhat", bad=bad):
                with self.assertRaisesRegex(ValueError, "'per_label_qhat'.*'A'.*\\[0, 1\\]"):
                    Gate.from_dict(mondrian)
        # Boundaries 0 and 1 load, and null (infinite) still loads
        # when the calibration is too small for alpha.
        data = self._valid()
        for ok in (0, 1):
            data["qhat"] = ok
            data["tau"] = 1.0 - ok
            self.assertEqual(Gate.from_dict(data).qhat, ok)
        data["n_calibration"] = 8
        data["calibration_stats"] = {}
        data["qhat"] = None
        data["tau"] = None
        self.assertTrue(math.isinf(Gate.from_dict(data).qhat))

    def test_top_prob_statistics_outside_unit_interval_rejected(self):
        # Both are statistics of top-label probabilities; outside
        # [0, 1] they silently corrupt the shift check's baseline.
        for bad in (-0.1, 1.5):
            data = self._valid()
            data["calibration_top_prob_mean"] = bad
            with self.subTest(field="mean", bad=bad):
                with self.assertRaisesRegex(ValueError, "'calibration_top_prob_mean'.*\\[0, 1\\]"):
                    Gate.from_dict(data)
        for bad in (-0.1, 2.0):
            data = self._valid()
            data["calibration_top_prob_quantiles"][50] = bad
            with self.subTest(field="quantiles", bad=bad):
                with self.assertRaisesRegex(ValueError, "'calibration_top_prob_quantiles' entry 50.*\\[0, 1\\]"):
                    Gate.from_dict(data)
        # Boundaries 0.5 (score-mode floor 1/len(labels)) and 1 load unchanged.
        data = self._valid()
        data["calibration_top_prob_mean"] = 0.5
        data["calibration_top_prob_quantiles"][0] = 0.5
        data["calibration_top_prob_quantiles"][-1] = 1
        self.assertEqual(Gate.from_dict(data).calibration_top_prob_mean, 0.5)

    def test_top_prob_quantiles_wrong_length_or_decreasing_rejected(self):
        # Written as 101 points, 0%..100%, non-decreasing; anything
        # else is a truncation/hand-edit corrupting the shift check.
        for bad in ([], [0.5] * 3, [0.5] * 100, [0.5] * 102):
            data = self._valid()
            data["calibration_top_prob_quantiles"] = bad
            with self.subTest(length=len(bad)):
                with self.assertRaisesRegex(
                    ValueError,
                    "'calibration_top_prob_quantiles' must have exactly 101 entries"
                    f".*got {len(bad)}",
                ):
                    Gate.from_dict(data)
        data = self._valid()
        data["calibration_top_prob_quantiles"] = [0.9] * 50 + [0.1] * 51
        with self.assertRaisesRegex(
            ValueError, "'calibration_top_prob_quantiles' must be non-decreasing; entry 50"
        ):
            Gate.from_dict(data)
        # Equal neighbours are fine (a constant baseline loads).
        data = self._valid()
        data["calibration_top_prob_quantiles"] = [0.5] * 101
        data["calibration_top_prob_mean"] = 0.5
        self.assertEqual(len(Gate.from_dict(data).calibration_top_prob_quantiles), 101)

    def test_top_prob_mean_outside_quantile_range_rejected(self):
        # The mean cannot lie outside its own quantiles' range; a
        # hand-edited mean corrupts the shift check's baseline.
        for bad in (0.01, 0.99):
            data = calibrate(
                [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20
            ).to_dict()
            data["calibration_top_prob_mean"] = bad
            with self.subTest(mean=bad):
                with self.assertRaisesRegex(
                    ValueError,
                    "'calibration_top_prob_mean' must lie within \\[0.9, 0.9\\]",
                ):
                    Gate.from_dict(data)
        # At-bound and valid gates load unchanged.
        data = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20
        ).to_dict()
        self.assertEqual(Gate.from_dict(data).calibration_top_prob_mean, 0.9)
        data = self._valid()
        self.assertEqual(
            Gate.from_dict(data).calibration_top_prob_mean,
            data["calibration_top_prob_mean"],
        )

    def test_cli_top_prob_mean_outside_quantile_range_exits_1_with_empty_stdout(self):
        data = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20
        ).to_dict()
        data["calibration_top_prob_mean"] = 0.01
        code, out, err = self._cli(["decide", "--score", "0.97"], data)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("'calibration_top_prob_mean'", err)

    def test_cli_top_prob_quantiles_wrong_length_exits_1_with_empty_stdout(self):
        data = self._valid()
        data["calibration_top_prob_quantiles"] = [0.5] * 3
        code, out, err = self._cli(["decide", "--score", "0.97"], data)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("'calibration_top_prob_quantiles'", err)

    def test_cli_top_prob_statistics_out_of_range_exits_1_with_empty_stdout(self):
        data = self._valid()
        data["calibration_top_prob_mean"] = 1.5
        code, out, err = self._cli(["decide", "--score", "0.97"], data)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("'calibration_top_prob_mean'", err)

    def test_bad_warnings_entries_rejected(self):
        # calibrate never writes empty, padded or duplicate warnings, so
        # a gate carrying one was hand-edited or corrupted.
        cases = (
            ([""], "'warnings' entry 0 must be a non-empty, unpadded string, got ''"),
            (["  "], "'warnings' entry 0 must be a non-empty, unpadded string, got '  '"),
            ([" x "], "'warnings' entry 0 must be a non-empty, unpadded string, got ' x '"),
            (["ok", "x "], "'warnings' entry 1 must be a non-empty, unpadded string, got 'x '"),
            (["x", "x"], "'warnings' contains duplicate warning 'x'"),
            (["x", "y", "x"], "'warnings' contains duplicate warning 'x'"),
        )
        for warnings, message in cases:
            data = self._valid()
            data["warnings"] = warnings
            with self.subTest(warnings=warnings):
                with self.assertRaisesRegex(ValueError, re.escape(message)):
                    Gate.from_dict(data)
        # Non-string entries keep their existing error.
        data = self._valid()
        data["warnings"] = [1]
        with self.assertRaisesRegex(ValueError, "'warnings' entries must be strings, got 1"):
            Gate.from_dict(data)
        # Safe controls: an empty list, a missing field, and distinct
        # unpadded entries load.
        for warnings in ([], None, ["x", "y"]):
            data = self._valid()
            if warnings is None:
                data.pop("warnings", None)
            else:
                data["warnings"] = warnings
            with self.subTest(warnings=warnings):
                self.assertEqual(Gate.from_dict(data).warnings, warnings or [])
        # A calibrate-written gate with real warnings round-trips unchanged.
        gate = calibrate([{"score": 0.9, "correct": True}] * 5)
        written = gate.to_dict()
        self.assertTrue(written["warnings"])
        self.assertEqual(Gate.from_dict(json.loads(json.dumps(written))).to_dict(), written)

    def test_cli_bad_warnings_gate_exits_1_with_empty_stdout(self):
        for warnings in ([" x "], ["x", "x"]):
            data = self._valid()
            data["warnings"] = warnings
            with self.subTest(warnings=warnings):
                code, out, err = self._cli(["decide", "--score", "0.97"], data)
                self.assertEqual(code, 1)
                self.assertEqual(out, "")
                self.assertIn("'warnings'", err)

    def test_cli_qhat_out_of_range_exits_1_with_empty_stdout(self):
        data = self._valid()
        data["qhat"] = 1.5
        code, out, err = self._cli(["decide", "--score", "0.97"], data)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("'qhat'", err)

    def test_cli_duplicate_labels_gate_exits_1_with_empty_stdout(self):
        data = self._valid()
        data["labels"] = ["A", "A"]
        code, out, err = self._cli(["decide", "--score", "0.97"], data)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("'labels'", err)

    def test_mondrian_per_label_keys_must_match_labels(self):
        base = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20, class_conditional=True
        ).to_dict()
        # Safe control: matching keys load unchanged.
        self.assertEqual(Gate.from_dict(json.loads(json.dumps(base))).to_dict(), base)
        # Extra key in either per-label map is rejected, naming field and label.
        for key, value in (("per_label_qhat", 0.5), ("per_label_n", 10)):
            data = json.loads(json.dumps(base))
            data[key]["Z"] = value
            with self.subTest(case="extra", key=key):
                with self.assertRaisesRegex(ValueError, f"{key!r}.*'Z'"):
                    Gate.from_dict(data)
        # Missing key in either per-label map is rejected, naming field and label.
        for key in ("per_label_qhat", "per_label_n"):
            data = json.loads(json.dumps(base))
            data[key].pop("B")
            with self.subTest(case="missing", key=key):
                with self.assertRaisesRegex(ValueError, f"{key!r}.*'B'"):
                    Gate.from_dict(data)
        # Non-Mondrian /1 and /3 gates remain unaffected.
        marginal = self._valid()
        self.assertEqual(Gate.from_dict(marginal).to_dict(), marginal)
        weighted = calibrate(
            [{"score": i / 20, "correct": True, "weight": 1} for i in range(1, 20)],
            weighted=True,
        ).to_dict()
        self.assertEqual(Gate.from_dict(weighted).to_dict(), weighted)

    def test_cli_mondrian_mismatched_per_label_keys_exits_1_with_empty_stdout(self):
        data = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20, class_conditional=True
        ).to_dict()
        data["per_label_qhat"]["Z"] = 0.5
        for argv in (["decide", "--probs", '{"A":0.9,"B":0.1}'], ["inspect"]):
            with self.subTest(argv=argv[0]):
                code, out, err = self._cli(argv, data)
                self.assertEqual(code, 1)
                self.assertEqual(out, "")
                self.assertIn("'per_label_qhat'", err)
                self.assertIn("'Z'", err)

    def test_non_finite_numbers_rejected(self):
        # Python's json accepts NaN/Infinity literals; infinite qhat is
        # stored as null, so a non-finite literal is a hand-edit error.
        cases = {
            "qhat": [float("nan"), float("inf"), float("-inf")],
            "alpha": [float("nan"), float("inf")],
            "calibration_top_prob_mean": [float("nan"), float("inf")],
        }
        for key, values in cases.items():
            for value in values:
                data = self._valid()
                data[key] = value
                with self.subTest(key=key, value=value):
                    with self.assertRaisesRegex(ValueError, repr(key)):
                        Gate.from_dict(json.loads(json.dumps(data)))
        data = self._valid()
        data["calibration_top_prob_quantiles"][50] = float("nan")
        with self.assertRaisesRegex(ValueError, "'calibration_top_prob_quantiles'"):
            Gate.from_dict(json.loads(json.dumps(data)))
        mondrian = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20, class_conditional=True
        ).to_dict()
        mondrian["per_label_qhat"]["A"] = float("nan")
        with self.assertRaisesRegex(ValueError, "'per_label_qhat'"):
            Gate.from_dict(json.loads(json.dumps(mondrian)))

    def test_cli_nan_qhat_gate_exits_1_with_empty_stdout(self):
        data = self._valid()
        data["qhat"] = float("nan")
        code, out, err = self._cli(["decide", "--score", "0.97"], data)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("'qhat'", err)

    def test_non_object_gate_rejected(self):
        with self.assertRaisesRegex(ValueError, "JSON object"):
            Gate.from_dict(["conformal-gate/1"])

    def test_valid_gates_of_each_format_still_load(self):
        marginal = self._valid()
        self.assertEqual(Gate.from_dict(marginal).to_dict(), marginal)
        mondrian = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20, class_conditional=True
        ).to_dict()
        self.assertEqual(Gate.from_dict(mondrian).to_dict(), mondrian)

    def test_top_prob_quantiles_below_label_floor_rejected(self):
        # Score mode (2 labels -> 0.5 floor): all 0.1 satisfies [0, 1] and
        # mean-in-range yet is impossible from calibrate.
        score_gate = self._valid()
        score_gate["calibration_top_prob_quantiles"] = [0.1] * 101
        score_gate["calibration_top_prob_mean"] = 0.1
        with self.assertRaisesRegex(ValueError, "'calibration_top_prob_quantiles'"):
            Gate.from_dict(score_gate)
        code, out, err = self._cli(["inspect"], score_gate)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("'calibration_top_prob_quantiles'", err)

        # Exact floor 0.5 (and within 1e-9 rounding tolerance) still loads.
        score_floor = self._valid()
        score_floor["calibration_top_prob_quantiles"][0] = 0.5 - 5e-10
        score_floor["calibration_top_prob_mean"] = 0.5
        self.assertEqual(Gate.from_dict(score_floor).calibration_top_prob_mean, 0.5)

        # 3-label probs mode across formats /1, /2 (Mondrian), and /3 (weighted):
        # floor is 1/3, so 0.2 fails while genuine uniform probs (1/3) load.
        probs_records = [
            {"probs": {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}, "label": lbl}
            for lbl in ("A", "B", "C")
            for _ in range(10)
        ]
        weighted_records = [
            {**rec, "weight": 1.0} for rec in probs_records
        ]
        gates = (
            calibrate(probs_records, alpha=0.2).to_dict(),
            calibrate(probs_records, alpha=0.5, class_conditional=True).to_dict(),
            calibrate(weighted_records, alpha=0.2, weighted=True).to_dict(),
        )
        for gate_dict in gates:
            with self.subTest(format=gate_dict["format"]):
                self.assertEqual(Gate.from_dict(gate_dict).to_dict(), gate_dict)
                bad = json.loads(json.dumps(gate_dict))
                bad["calibration_top_prob_quantiles"] = [0.2] * 101
                bad["calibration_top_prob_mean"] = 0.2
                with self.assertRaisesRegex(
                    ValueError, "'calibration_top_prob_quantiles'"
                ):
                    Gate.from_dict(bad)
        weighted = calibrate(
            [{"score": i / 20, "correct": True, "weight": 1} for i in range(1, 20)], weighted=True
        ).to_dict()
        self.assertEqual(Gate.from_dict(weighted).to_dict(), weighted)
        # Too little calibration for alpha: qhat is null and still loads.
        small = calibrate([{"score": 0.9, "correct": True}] * 3, alpha=0.1).to_dict()
        self.assertIsNone(small["qhat"])
        self.assertTrue(math.isinf(Gate.from_dict(small).qhat))

    def test_coverage_checked_against_emit_bounds(self):
        """#71: emitted-correct records are always covered and emitted-wrong
        ones never, so emit*(1-sel) <= coverage <= emit*(1-sel) + abstain."""
        def gate():
            records = (
                [{"probs": {"A": 0.95, "B": 0.05}, "label": "A"}] * 80
                + [{"probs": {"A": 0.6, "B": 0.4}, "label": "B"}] * 20
            )
            data = json.loads(json.dumps(calibrate(records, alpha=0.2).to_dict()))
            stats = data["calibration_stats"]
            # The issue's repro shape: everything below is what calibrate()
            # could have written, then coverage is hand-edited.
            stats.update(coverage=1.0, emit_rate=0.8, abstain_rate=0.2,
                         selective_error=0.0, marginal_emitted_error=0.0)
            stats["per_label"] = {
                "A": {"n": 80, "coverage": 1.0, "emit_rate": 1.0, "selective_error": 0.0},
                "B": {"n": 20, "coverage": 1.0, "emit_rate": 0.0, "selective_error": None},
            }
            return data

        Gate.from_dict(gate())   # precondition: the unedited gate loads
        # Top level below the emitted-correct floor (0.8), with the buckets
        # edited too so the n-weighted reconciliation still agrees.
        data = gate()
        data["calibration_stats"]["coverage"] = 0.5
        for bucket in data["calibration_stats"]["per_label"].values():
            bucket["coverage"] = 0.5
        with self.assertRaisesRegex(ValueError, "'calibration_stats' 'coverage'"):
            Gate.from_dict(data)
        code, out, err = self._cli(["inspect"], data)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("'calibration_stats'", err)
        self.assertIn("'coverage'", err)
        # Top level above the ceiling: emit 0.5 with 20% wrong leaves
        # 0.4 + 0.5 at most.
        data = gate()
        data["calibration_stats"].pop("per_label")
        data["calibration_stats"].update(
            emit_rate=0.5, abstain_rate=0.5, selective_error=0.2,
            marginal_emitted_error=0.1, coverage=0.95)
        with self.assertRaisesRegex(ValueError, "'calibration_stats' 'coverage'"):
            Gate.from_dict(data)
        # Per bucket: names per_label and the label.
        data = gate()
        bucket = data["calibration_stats"]["per_label"]["A"]
        bucket.update(emit_rate=0.5, selective_error=0.0, coverage=0.4)
        data["calibration_stats"].pop("emit_rate")   # keep #66 out of the way
        data["calibration_stats"].pop("abstain_rate")
        data["calibration_stats"].pop("coverage")    # and #68
        with self.assertRaisesRegex(ValueError, "'per_label' entry 'A' 'coverage'"):
            Gate.from_dict(data)
        code, out, err = self._cli(["inspect"], data)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("'per_label'", err)
        self.assertIn("'A'", err)
        # Controls that still load.
        controls = []
        # coverage exactly at the floor and at the ceiling (and within
        # 6-decimal rounding slack of them).
        for coverage in (0.4, 0.9, 0.399999, 0.900001):
            data = gate()
            data["calibration_stats"].pop("per_label")
            data["calibration_stats"].pop("n", None)  # slack values are not integer counts at n=100 (#76)
            data["calibration_stats"].update(
                emit_rate=0.5, abstain_rate=0.5, selective_error=0.2,
                marginal_emitted_error=0.1, coverage=coverage)
            controls.append(data)
        # A bucket that emits nothing (null selective): only the ceiling
        # applies, so any coverage loads.
        data = gate()
        data["calibration_stats"]["per_label"]["B"]["coverage"] = 0.0
        data["calibration_stats"].pop("coverage")
        controls.append(data)
        # Stats or buckets missing any of coverage/emit_rate/selective_error.
        for key in ("coverage", "emit_rate", "selective_error"):
            data = gate()
            data["calibration_stats"]["coverage"] = 0.5
            data["calibration_stats"].pop("per_label")
            data["calibration_stats"].pop(key)
            if key == "emit_rate":
                data["calibration_stats"].pop("abstain_rate")
            if key == "selective_error":
                data["calibration_stats"].pop("marginal_emitted_error")
            controls.append(data)
            data = gate()
            data["calibration_stats"].pop("coverage")
            bucket = data["calibration_stats"]["per_label"]["A"]
            bucket["coverage"] = 0.3
            bucket.pop(key)
            data["calibration_stats"].pop("emit_rate")
            data["calibration_stats"].pop("abstain_rate")
            controls.append(data)
        for data in controls:
            Gate.from_dict(data)
        # calibrate-written gates load (the real data sits on the bounds).
        for seed in (1, 2, 3):
            Gate.from_dict(json.loads(json.dumps(
                calibrate(simulated_judge_records(200, seed=seed), alpha=0.1).to_dict())))

    def test_mean_prediction_set_size_checked_against_emit_bounds(self):
        """#74: emitted records have set size 1 and abstained records have
        set size 0 or [2, len(labels)], so emit <= mean <= emit + (1-emit)*k."""
        def gate():
            records = (
                [{"probs": {"A": 0.95, "B": 0.05}, "label": "A"}] * 80
                + [{"probs": {"A": 0.6, "B": 0.4}, "label": "B"}] * 20
            )
            data = json.loads(json.dumps(calibrate(records, alpha=0.2).to_dict()))
            stats = data["calibration_stats"]
            stats.pop("per_label", None)
            stats.update(
                emit_rate=0.8, abstain_rate=0.2,
                selective_error=0.0, marginal_emitted_error=0.0,
                coverage=1.0, mean_prediction_set_size=1.0,
            )
            return data

        Gate.from_dict(gate())

        # Below lower bound (emit_rate=0.8, mean=0.5).
        low = gate()
        low["calibration_stats"]["mean_prediction_set_size"] = 0.5
        with self.assertRaisesRegex(ValueError, "'calibration_stats' 'mean_prediction_set_size'"):
            Gate.from_dict(low)
        code, out, err = self._cli(["inspect"], low)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("'calibration_stats'", err)
        self.assertIn("'mean_prediction_set_size'", err)

        # Above upper bound (2 labels, emit_rate=0.8 -> ceiling 1.2, mean=1.9).
        high = gate()
        high["calibration_stats"]["mean_prediction_set_size"] = 1.9
        with self.assertRaisesRegex(ValueError, "'calibration_stats' 'mean_prediction_set_size'"):
            Gate.from_dict(high)
        code, out, err = self._cli(["inspect"], high)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("'calibration_stats'", err)
        self.assertIn("'mean_prediction_set_size'", err)

        # Controls: exact bounds (including emit=1/mean=1 and emit=0/mean=0),
        # and stats missing either field.
        for emit, mean in ((0.8, 0.8), (0.8, 1.2), (1.0, 1.0), (0.0, 0.0), (0.0, 2.0)):
            data = gate()
            stats = data["calibration_stats"]
            stats.update(
                emit_rate=emit,
                abstain_rate=round(1.0 - emit, 6),
                selective_error=None if emit == 0 else 0.0,
                marginal_emitted_error=0.0,
                coverage=emit,
                mean_prediction_set_size=mean,
            )
            Gate.from_dict(data)

        missing_emit = gate()
        missing_emit["calibration_stats"].pop("emit_rate")
        missing_emit["calibration_stats"].pop("abstain_rate")
        missing_emit["calibration_stats"]["mean_prediction_set_size"] = 0.5
        Gate.from_dict(missing_emit)

        missing_mean = gate()
        missing_mean["calibration_stats"].pop("mean_prediction_set_size")
        Gate.from_dict(missing_mean)

        # calibrate-written gates load.
        for seed in (1, 2, 3):
            Gate.from_dict(json.loads(json.dumps(
                calibrate(simulated_judge_records(200, seed=seed), alpha=0.1).to_dict())))

    def test_rates_checked_against_integer_counts(self):
        """#76: rates must correspond to an integer count at stated n."""
        def gate():
            data = json.loads(json.dumps(
                calibrate(simulated_judge_records(200, seed=1), alpha=0.1).to_dict()
            ))
            data["calibration_stats"].pop("per_label", None)
            return data

        Gate.from_dict(gate())

        # Impossible coverage at n=200 (0.904 * 200 = 180.8).
        bad_cov = gate()
        bad_cov["calibration_stats"]["coverage"] = 0.904
        with self.assertRaisesRegex(ValueError, "'calibration_stats' 'coverage'"):
            Gate.from_dict(bad_cov)
        code, out, err = self._cli(["inspect"], bad_cov)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("'calibration_stats'", err)
        self.assertIn("'coverage'", err)

        # Impossible mean_prediction_set_size at n=200 (1.254 * 200 = 250.8).
        bad_mean = gate()
        bad_mean["calibration_stats"]["mean_prediction_set_size"] = 1.254
        with self.assertRaisesRegex(ValueError, "'calibration_stats' 'mean_prediction_set_size'"):
            Gate.from_dict(bad_mean)
        code, out, err = self._cli(["inspect"], bad_mean)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("'calibration_stats'", err)
        self.assertIn("'mean_prediction_set_size'", err)

        # Control: stats without n load even with arbitrary 6-decimal rates.
        no_n = gate()
        no_n["calibration_stats"].pop("n")
        no_n["calibration_stats"]["coverage"] = 0.904
        no_n["calibration_stats"]["mean_prediction_set_size"] = 1.254
        Gate.from_dict(no_n)

        # Control: large n (>= 1_000_000) is not falsely rejected.
        large = gate()
        large["n_calibration"] = 1_000_000
        large["calibration_stats"]["n"] = 1_000_000
        large["calibration_stats"]["coverage"] = 0.904001
        Gate.from_dict(large)

        # Control: calibrate-written gates round-trip.
        for seed in (1, 2, 3):
            Gate.from_dict(json.loads(json.dumps(
                calibrate(simulated_judge_records(200, seed=seed), alpha=0.1).to_dict())))

    def test_per_label_rates_checked_against_integer_counts(self):
        """#78: per_label bucket rates must match integer counts at bucket n."""
        def gate():
            records = (
                [{"probs": {"A": 0.95, "B": 0.05}, "label": "A"}] * 20
                + [{"probs": {"A": 0.6, "B": 0.4}, "label": "B"}] * 20
            )
            data = json.loads(json.dumps(calibrate(records, alpha=0.1).to_dict()))
            # Use clean synthetic buckets (total n=40) with top-level rates
            # dropped so only the per_label integer-count check fires.
            stats = data["calibration_stats"]
            for key in ("coverage", "emit_rate", "abstain_rate",
                        "selective_error", "marginal_emitted_error",
                        "mean_prediction_set_size"):
                stats.pop(key, None)
            stats["per_label"] = {
                "A": {"n": 20, "coverage": 0.9, "emit_rate": 0.5, "selective_error": 0.0},
                "B": {"n": 20, "coverage": 0.9, "emit_rate": 0.5, "selective_error": 0.0},
            }
            return data

        Gate.from_dict(gate())

        # Impossible coverage at bucket n=20 (0.904 * 20 = 18.08).
        bad_cov = gate()
        bad_cov["calibration_stats"]["per_label"]["B"]["coverage"] = 0.904
        with self.assertRaisesRegex(ValueError, "'per_label' entry 'B' 'coverage'"):
            Gate.from_dict(bad_cov)
        code, out, err = self._cli(["inspect"], bad_cov)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("'calibration_stats'", err)
        self.assertIn("'per_label'", err)
        self.assertIn("'B'", err)
        self.assertIn("'coverage'", err)

        # Impossible selective_error at bucket emitted=10 (0.25 * 10 = 2.5).
        bad_sel = gate()
        bad_sel["calibration_stats"]["per_label"]["B"].update(
            selective_error=0.25, coverage=0.7,
        )
        with self.assertRaisesRegex(ValueError, "'per_label' entry 'B' 'selective_error'"):
            Gate.from_dict(bad_sel)

        # Control: bucket without n loads with arbitrary 6-decimal rate.
        no_n = gate()
        no_n["calibration_stats"]["per_label"]["B"].pop("n")
        no_n["calibration_stats"]["per_label"]["B"]["coverage"] = 0.904
        Gate.from_dict(no_n)

        # Control: null selective_error when emit_rate == 0 loads.
        null_sel = gate()
        null_sel["calibration_stats"]["per_label"]["B"].update(
            emit_rate=0.0, selective_error=None, coverage=0.5,
        )
        Gate.from_dict(null_sel)

        # Control: large bucket n (>= 1_000_000) is not falsely rejected.
        large = gate()
        large["n_calibration"] = 1_000_020
        large["calibration_stats"]["n"] = 1_000_020
        large["calibration_stats"]["per_label"]["B"].update(
            n=1_000_000, coverage=0.904001, emit_rate=0.5, selective_error=0.0,
        )
        Gate.from_dict(large)

        # Control: calibrate-written gates round-trip.
        for seed in (1, 2, 3):
            Gate.from_dict(json.loads(json.dumps(
                calibrate(simulated_judge_records(200, seed=seed), alpha=0.1).to_dict())))

    def test_calibration_stats_contents_validated(self):
        cases = {
            "bogus key": {"bogus": 1},
            "coverage out of range": {"coverage": 7},
            "wrong-typed rate": {"emit_rate": "high"},
            "bool count": {"n": True},
            "alpha out of range": {"alpha": 1.5},
            "alpha disagrees with gate": {"alpha": 0.5},
            "n disagrees with gate": {"n": 9999},
            "set size too large": {"mean_prediction_set_size": 99},
            "unknown per-label key": {"per_label": {"nope": {"n": 1}}},
            "per-label rate out of range": {
                "per_label": {"correct": {"n": 1, "coverage": 2}}
            },
        }
        for label, stats in cases.items():
            with self.subTest(label=label):
                data = self._valid()
                data["calibration_stats"] = stats
                with self.assertRaisesRegex(ValueError, "'calibration_stats'"):
                    Gate.from_dict(data)
        data = self._valid()
        data["calibration_stats"] = {"bogus": 1}
        code, out, err = self._cli(["inspect"], data)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("'calibration_stats'", err)
        data = self._valid()
        data["calibration_stats"]["n"] = data["n_calibration"] + 1
        code, out, err = self._cli(["inspect"], data)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("'calibration_stats' 'n'", err)
        # Per-label bucket counts must sum to stats n (#62).
        data = self._valid()
        bucket = next(iter(data["calibration_stats"]["per_label"].values()))
        bucket["n"] = 999
        # Drop the bucket rates: at n=999 they are not integer counts
        # (#78) and would fire before the counts-sum check (#62).
        for key in ("coverage", "emit_rate", "selective_error"):
            bucket.pop(key, None)
        with self.assertRaisesRegex(ValueError, "'per_label' counts"):
            Gate.from_dict(data)
        code, out, err = self._cli(["inspect"], data)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("'calibration_stats'", err)
        self.assertIn("'per_label'", err)
        # emit_rate + abstain_rate must sum to 1 (#63).
        data = self._valid()
        data["calibration_stats"]["emit_rate"] = 0.9
        data["calibration_stats"]["abstain_rate"] = 0.9
        with self.assertRaisesRegex(ValueError, "'emit_rate'"):
            Gate.from_dict(data)
        code, out, err = self._cli(["inspect"], data)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("'calibration_stats'", err)
        self.assertIn("'abstain_rate'", err)
        # Controls: only one rate present, and 6-decimal rounding
        # slack, still load.
        for mutate in (
            lambda s: s.pop("abstain_rate"),
            lambda s: s.pop("emit_rate"),
            lambda s: (s.pop("per_label", None), s.pop("n", None), s.update(emit_rate=0.333333, abstain_rate=0.666667,
                           selective_error=0.0, marginal_emitted_error=0.0)),
        ):
            data = self._valid()
            mutate(data["calibration_stats"])
            Gate.from_dict(data)
        # selective/marginal error invariant (#64).
        for upd in (
            dict(emit_rate=0.5, abstain_rate=0.5, selective_error=0.2,
                 marginal_emitted_error=0.9),
            dict(emit_rate=0.5, abstain_rate=0.5, selective_error=None),
            dict(emit_rate=0, abstain_rate=1, selective_error=0.2,
                 marginal_emitted_error=0),
        ):
            data = self._valid()
            data["calibration_stats"].update(upd)
            with self.assertRaisesRegex(ValueError, "'selective_error'|'marginal_emitted_error'"):
                Gate.from_dict(data)
        data = self._valid()
        data["calibration_stats"].update(
            emit_rate=0.5, abstain_rate=0.5, selective_error=0.2,
            marginal_emitted_error=0.9)
        code, out, err = self._cli(["inspect"], data)
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("'calibration_stats'", err)
        self.assertIn("'marginal_emitted_error'", err)
        # Controls: consistent triple, abstain-everything null, and
        # stats missing any of the three fields still load. (coverage
        # is moved with the triple so it stays inside the #71 bounds.)
        for upd in (
            dict(emit_rate=0.5, abstain_rate=0.5, selective_error=0.2,
                 marginal_emitted_error=0.1, coverage=0.85),
            dict(emit_rate=0, abstain_rate=1, selective_error=None,
                 marginal_emitted_error=0),
        ):
            data = self._valid()
            data["calibration_stats"].pop("per_label", None)
            data["calibration_stats"].update(upd)
            Gate.from_dict(data)
        for key in ("selective_error", "emit_rate", "marginal_emitted_error"):
            data = self._valid()
            data["calibration_stats"].pop(key)
            if key == "emit_rate":
                data["calibration_stats"].pop("abstain_rate", None)
            Gate.from_dict(data)
        # Per-label bucket selective/emit invariant (#65).
        for upd in (
            dict(emit_rate=0.5, selective_error=None),
            dict(emit_rate=0, selective_error=0.2),
        ):
            data = self._valid()
            label, bucket = next(
                iter(data["calibration_stats"]["per_label"].items()))
            bucket.update(upd)
            with self.assertRaisesRegex(ValueError, "'selective_error'"):
                Gate.from_dict(data)
            code, out, err = self._cli(["inspect"], data)
            self.assertEqual(code, 1)
            self.assertEqual(out, "")
            self.assertIn("'calibration_stats'", err)
            self.assertIn(repr(label), err)
            self.assertIn("'emit_rate'", err)
        # Controls: bucket abstaining on everything (null selective,
        # emit 0), and buckets missing either field, still load.
        for upd in (
            dict(emit_rate=0, selective_error=None),
            dict(selective_error=0.0),
        ):
            data = self._valid()
            data["calibration_stats"].pop("emit_rate", None)
            bucket = next(
                iter(data["calibration_stats"]["per_label"].values()))
            if "emit_rate" not in upd:
                # Half the bucket, as an exact integer count (#78).
                upd = dict(upd, emit_rate=round(round(bucket["n"] / 2) / bucket["n"], 6))
            bucket.update(upd)
            Gate.from_dict(data)
        for key in ("selective_error", "emit_rate"):
            data = self._valid()
            bucket = next(
                iter(data["calibration_stats"]["per_label"].values()))
            bucket.pop(key)
            Gate.from_dict(data)
        # Per-label n-weighted emit_rate reconciliation with top-level emit_rate (#66).
        data = self._valid()
        stats = data["calibration_stats"]
        buckets = list(stats["per_label"].values())
        if len(buckets) >= 2:
            half = stats["n"] // 2
            buckets[0]["n"] = half
            buckets[0]["emit_rate"] = 0.5
            buckets[0]["selective_error"] = 0.0
            buckets[1]["n"] = stats["n"] - half
            buckets[1]["emit_rate"] = 1.0
            buckets[1]["selective_error"] = 0.0
            for extra in buckets[2:]:
                extra["n"] = 0
                extra["emit_rate"] = 0.0
                extra["selective_error"] = None
            # Everything emitted correctly covers everything (#71 bounds).
            stats["coverage"] = 1.0
            for bucket in buckets:
                bucket["coverage"] = stats["coverage"]
            stats["emit_rate"] = 1.0
            stats["abstain_rate"] = 0.0
            stats["selective_error"] = 0.0
            stats["marginal_emitted_error"] = 0.0
            # emit_rate 1 forces mean set size 1 (#74 bounds).
            stats["mean_prediction_set_size"] = 1.0
            with self.assertRaisesRegex(ValueError, "per_label"):
                Gate.from_dict(data)
            code, out, err = self._cli(["inspect"], data)
            self.assertEqual(code, 1)
            self.assertEqual(out, "")
            self.assertIn("'calibration_stats'", err)
            self.assertIn("'per_label'", err)
            self.assertIn("'emit_rate'", err)
            # Controls: missing bucket n/emit_rate or missing stats n/emit_rate still load.
            for mutate in (
                lambda d: d["calibration_stats"].pop("emit_rate"),
                lambda d: d["calibration_stats"].pop("n"),
                lambda d: next(iter(d["calibration_stats"]["per_label"].values())).pop("emit_rate"),
                lambda d: next(iter(d["calibration_stats"]["per_label"].values())).pop("n"),
            ):
                ctrl = json.loads(json.dumps(data))
                mutate(ctrl)
                Gate.from_dict(ctrl)
        # Per-label n-weighted coverage reconciliation (#68).
        data = self._valid()
        stats = data["calibration_stats"]
        buckets = list(stats["per_label"].values())
        if len(buckets) >= 2:
            half = stats["n"] // 2
            buckets[0]["n"] = half
            buckets[0]["coverage"] = 0.5
            buckets[1]["n"] = stats["n"] - half
            buckets[1]["coverage"] = 0.5
            for extra in buckets[2:]:
                extra["n"] = 0
                extra["coverage"] = 0.0
            # Every rate stays inside the #71 coverage bounds and the
            # emit/selective reconciliations; only the n-weighted
            # coverage disagrees with the top level.
            for bucket in buckets:
                bucket["emit_rate"] = 0.5
                bucket["selective_error"] = 0.0
            stats.update(emit_rate=0.5, abstain_rate=0.5, selective_error=0.0,
                         marginal_emitted_error=0.0)
            stats["coverage"] = 1.0
            with self.assertRaisesRegex(ValueError, "per_label"):
                Gate.from_dict(data)
            code, out, err = self._cli(["inspect"], data)
            self.assertEqual(code, 1)
            self.assertEqual(out, "")
            self.assertIn("'calibration_stats'", err)
            self.assertIn("'per_label'", err)
            self.assertIn("'coverage'", err)
            for mutate in (
                lambda d: d["calibration_stats"].pop("coverage"),
                lambda d: d["calibration_stats"].pop("n"),
                lambda d: next(iter(d["calibration_stats"]["per_label"].values())).pop("coverage"),
                lambda d: next(iter(d["calibration_stats"]["per_label"].values())).pop("n"),
            ):
                ctrl = json.loads(json.dumps(data))
                mutate(ctrl)
                Gate.from_dict(ctrl)
        # Per-label emitted-weighted selective_error reconciliation (#69).
        data = self._valid()
        stats = data["calibration_stats"]
        buckets = list(stats["per_label"].values())
        if len(buckets) >= 2 and stats["selective_error"] is not None:
            # Buckets stay consistent with every other check; only the
            # top-level selective_error claims less than they back. (A
            # higher claim would also push coverage over its #71 ceiling.)
            claimed = round(stats["selective_error"] - 0.05, 6)
            stats["selective_error"] = claimed
            stats["marginal_emitted_error"] = round(claimed * stats["emit_rate"], 6)
            stats.pop("n", None)  # claimed rates are not integer counts at n (#76)
            with self.assertRaisesRegex(ValueError, "per_label"):
                Gate.from_dict(data)
            code, out, err = self._cli(["inspect"], data)
            self.assertEqual(code, 1)
            self.assertEqual(out, "")
            self.assertIn("'calibration_stats'", err)
            self.assertIn("'per_label'", err)
            self.assertIn("'selective_error'", err)
            # Controls: a bucket missing n, emit_rate or selective_error,
            # and stats with no top-level selective_error, still load.
            for mutate in (
                lambda d: next(iter(d["calibration_stats"]["per_label"].values())).pop("n"),
                lambda d: next(iter(d["calibration_stats"]["per_label"].values())).pop("emit_rate"),
                lambda d: next(iter(d["calibration_stats"]["per_label"].values())).pop("selective_error"),
                lambda d: d["calibration_stats"].pop("selective_error"),
            ):
                ctrl = json.loads(json.dumps(data))
                mutate(ctrl)
                Gate.from_dict(ctrl)
        # Control: a bucket that emits nothing (null selective_error)
        # does not count, and the rest still reconcile.
        records = (
            [{"probs": {"A": 0.95, "B": 0.05}, "label": "A"}] * 40
            + [{"probs": {"A": 0.6, "B": 0.4}, "label": "B"}] * 10
        )
        gate_dict = json.loads(json.dumps(calibrate(records, alpha=0.2).to_dict()))
        per_label = gate_dict["calibration_stats"]["per_label"]
        self.assertIsNone(per_label["B"]["selective_error"])   # precondition
        self.assertEqual(Gate.from_dict(gate_dict).to_dict(), gate_dict)
        # Control: emitted-weighted, not n-weighted. A large bucket that
        # emits little and a small one that emits all of its records.
        data = self._valid()
        stats = data["calibration_stats"]
        buckets = list(stats["per_label"].values())
        if len(buckets) == 2:
            # coverage 0.9 everywhere fits every #71 bound, before and
            # after the selective_error edit below.
            buckets[0].update(n=150, coverage=0.9, emit_rate=round(10 / 150, 6),
                              selective_error=0.5)       # 10 emitted, 5 wrong
            buckets[1].update(n=50, coverage=0.9, emit_rate=1.0,
                              selective_error=0.1)       # 50 emitted, 5 wrong
            stats.update(n=200, coverage=0.9, emit_rate=0.3, abstain_rate=0.7,
                         selective_error=round(10 / 60, 6),
                         marginal_emitted_error=round(10 / 200, 6))
            Gate.from_dict(data)
            stats["selective_error"] = round((0.5 * 150 + 0.1 * 50) / 200, 6)  # n-weighted: wrong
            stats["marginal_emitted_error"] = round(stats["selective_error"] * 0.3, 6)
            with self.assertRaisesRegex(ValueError, "selective_error"):
                Gate.from_dict(data)
        # Controls: stats without n or without per_label still load.
        for mutate in (
            lambda s: s.pop("n"),
            lambda s: s.pop("per_label"),
        ):
            data = self._valid()
            mutate(data["calibration_stats"])
            Gate.from_dict(data)

        # Controls: calibrate-written stats round-trip in /1, /2, /3;
        # absent/empty stats still load.
        probs_records = [
            {"probs": {"A": 0.9, "B": 0.1}, "label": "A"} for _ in range(30)
        ]
        gates = (
            self._valid(),
            calibrate(probs_records, alpha=0.2, class_conditional=True).to_dict(),
            calibrate(
                [{**rec, "weight": 1.0} for rec in probs_records],
                alpha=0.2, weighted=True,
            ).to_dict(),
        )
        for gate_dict in gates:
            with self.subTest(format=gate_dict["format"]):
                gate_dict = json.loads(json.dumps(gate_dict))
                self.assertEqual(Gate.from_dict(gate_dict).to_dict(), gate_dict)
        for mutate in (
            lambda d: d.update(calibration_stats={}),
            lambda d: d.pop("calibration_stats"),
        ):
            data = self._valid()
            mutate(data)
            self.assertEqual(Gate.from_dict(data).calibration_stats, {})

    def test_format_and_class_conditional_must_agree(self):
        marginal = self._valid()
        mondrian = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20, class_conditional=True
        ).to_dict()
        weighted = calibrate(
            [{"score": i / 20, "correct": True, "weight": 1} for i in range(1, 20)], weighted=True
        ).to_dict()
        deleted = dict(mondrian)
        del deleted["class_conditional"]
        cases = {
            "/2 flipped to false": dict(mondrian, class_conditional=False),
            "/2 field deleted": deleted,
            "/1 with true": dict(mondrian, format="conformal-gate/1"),
            "/3 with true": dict(weighted, class_conditional=True),
        }
        for case, data in cases.items():
            with self.subTest(case=case):
                with self.assertRaisesRegex(ValueError, "'format' and 'class_conditional' disagree"):
                    Gate.from_dict(data)
        # Safe control: /1 and /3 without the field still load as marginal.
        for data in (marginal, weighted):
            data = dict(data)
            del data["class_conditional"]
            with self.subTest(absent=data["format"]):
                self.assertIs(Gate.from_dict(data).class_conditional, False)
        # A truthy non-bool argument still saves a gate that loads.
        saved = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20, class_conditional=1
        ).to_dict()
        self.assertIs(Gate.from_dict(saved).class_conditional, True)

    def test_non_boolean_class_conditional_rejected(self):
        mondrian = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20, class_conditional=True
        ).to_dict()
        weighted = calibrate(
            [{"score": i / 20, "correct": True, "weight": 1} for i in range(1, 20)], weighted=True
        ).to_dict()
        for gate_data in (self._valid(), mondrian, weighted):
            for value in ("yes", "false", 1, 0, None):
                data = dict(gate_data, class_conditional=value)
                with self.subTest(format=data["format"], value=value):
                    with self.assertRaisesRegex(ValueError, "'class_conditional' must be true or false"):
                        Gate.from_dict(data)

    def test_cli_bad_class_conditional_exits_1_with_empty_stdout(self):
        mondrian = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20, class_conditional=True
        ).to_dict()
        for value in (False, "yes"):
            data = dict(mondrian, class_conditional=value)
            for argv in (["decide", "--probs", '{"A":0.9,"B":0.1}'], ["inspect"]):
                with self.subTest(argv=argv[0], value=value):
                    code, out, err = self._cli(argv, data)
                    self.assertEqual(code, 1)
                    self.assertEqual(out, "")
                    self.assertIn("error:", err)
                    self.assertIn("'class_conditional'", err)
                    self.assertNotIn("Traceback", err)

    def test_pooled_and_weighted_gates_reject_per_label_fields(self):
        pooled = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20
        ).to_dict()
        weighted = calibrate(
            [{"score": i / 20, "correct": True, "weight": 1} for i in range(1, 20)],
            weighted=True,
        ).to_dict()
        mondrian = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20,
            class_conditional=True,
        ).to_dict()
        for base in (pooled, weighted):
            for field_name, payload in (
                ("per_label_qhat", {"A": 0.1, "B": 0.1}),
                ("per_label_n", {"A": 10, "B": 10}),
            ):
                bad = dict(base, **{field_name: payload})
                with self.subTest(format=base["format"], field=field_name):
                    with self.assertRaisesRegex(ValueError, f"'{field_name}'"):
                        Gate.from_dict(bad)
            # Both non-empty at once is also rejected.
            both = dict(
                base,
                per_label_qhat={"A": 0.1, "B": 0.1},
                per_label_n={"A": 10, "B": 10},
            )
            with self.subTest(format=base["format"], field="both"):
                with self.assertRaisesRegex(ValueError, "per_label_"):
                    Gate.from_dict(both)
            # Controls: empty dicts as written by calibrate, or fields absent.
            self.assertIs(Gate.from_dict(base).class_conditional, False)
            stripped = {
                k: v for k, v in base.items()
                if k not in ("per_label_qhat", "per_label_n")
            }
            self.assertIs(Gate.from_dict(stripped).class_conditional, False)
        # Control: valid class-conditional /2 gate loads unchanged.
        self.assertIs(Gate.from_dict(mondrian).class_conditional, True)

    def test_cli_pooled_per_label_fields_exit_1_with_empty_stdout(self):
        pooled = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20
        ).to_dict()
        weighted = calibrate(
            [{"score": i / 20, "correct": True, "weight": 1} for i in range(1, 20)],
            weighted=True,
        ).to_dict()
        cases = [
            (dict(pooled, per_label_qhat={"A": 0.1}), "per_label_qhat",
             ["decide", "--probs", '{"A":0.9,"B":0.1}']),
            (dict(pooled, per_label_n={"A": 20}), "per_label_n", ["inspect"]),
            (dict(weighted, per_label_qhat={"correct": 0.1}), "per_label_qhat",
             ["decide", "--score", "0.9", "--weight", "1"]),
            (dict(weighted, per_label_n={"correct": 19}), "per_label_n", ["inspect"]),
        ]
        for data, field_name, argv in cases:
            with self.subTest(format=data["format"], field=field_name, cmd=argv[0]):
                code, out, err = self._cli(argv, data)
                self.assertEqual(code, 1)
                self.assertEqual(out, "")
                self.assertIn("error:", err)
                self.assertIn(f"'{field_name}'", err)
                self.assertNotIn("Traceback", err)

    def test_tau_inconsistent_with_qhat_rejected(self):
        base = self._valid()
        expected_tau = 1.0 - base["qhat"]
        # Hand-edited mismatched or non-numeric tau is rejected.
        for bad_tau in (
            0.1,
            expected_tau + 0.01,
            expected_tau - 0.0001,
            "0.25",
            True,
            float("nan"),
            float("inf"),
        ):
            data = dict(base, tau=bad_tau)
            with self.subTest(tau=bad_tau):
                with self.assertRaisesRegex(ValueError, "'tau'"):
                    Gate.from_dict(data)
        # Non-null tau when qhat is null (infinite / always-abstain) is rejected.
        always_abstain = calibrate([{"score": 0.9, "correct": True}] * 3, alpha=0.1).to_dict()
        self.assertIsNone(always_abstain["qhat"])
        self.assertIsNone(always_abstain["tau"])
        with self.assertRaisesRegex(ValueError, "'tau'"):
            Gate.from_dict(dict(always_abstain, tau=0.5))
        # Controls: tau absent, tau matching within 6dp rounding, and tau=None with qhat=None.
        without_tau = {k: v for k, v in base.items() if k != "tau"}
        self.assertAlmostEqual(Gate.from_dict(without_tau).tau, expected_tau)
        rounded_tau = dict(base, qhat=1 / 3, tau=round(1.0 - 1 / 3, 6))
        self.assertAlmostEqual(Gate.from_dict(rounded_tau).tau, 2 / 3)
        self.assertTrue(math.isinf(Gate.from_dict(always_abstain).qhat))

    def test_cli_inconsistent_tau_exits_1_with_empty_stdout(self):
        bad = dict(self._valid(), tau=0.1)
        for argv in (["decide", "--score", "0.97"], ["inspect"]):
            with self.subTest(cmd=argv[0]):
                code, out, err = self._cli(argv, bad)
                self.assertEqual(code, 1)
                self.assertEqual(out, "")
                self.assertIn("error:", err)
                self.assertIn("'tau'", err)
                self.assertNotIn("Traceback", err)

    def test_unknown_top_level_fields_rejected_each_format(self):
        gates = [
            calibrate(simulated_judge_records(200, seed=3), alpha=0.1),
            calibrate(
                [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20
                + [{"probs": {"A": 0.2, "B": 0.8}, "label": "B"}] * 20,
                alpha=0.1, class_conditional=True,
            ),
            calibrate(
                [{"score": i / 20, "correct": True, "weight": 1}
                 for i in range(1, 20)],
                alpha=0.1, weighted=True,
            ),
        ]
        self.assertEqual(
            [gate.to_dict()["format"] for gate in gates],
            ["conformal-gate/1", "conformal-gate/2", "conformal-gate/3"],
        )
        for gate in gates:
            data = gate.to_dict()
            with self.subTest(format=data["format"]):
                # Control: a valid gate of each format round-trips,
                # including per-label fields on /2 and the
                # weighted-only fields on /3.
                self.assertEqual(Gate.from_dict(data).to_dict(), data)
                with self.assertRaisesRegex(ValueError, "'bogus_field'"):
                    Gate.from_dict(dict(data, bogus_field=123))
                with self.assertRaisesRegex(
                    ValueError, "'bogus_field'.*'tau2'|'tau2'.*'bogus_field'"
                ):
                    Gate.from_dict(dict(data, bogus_field=123, tau2=0.5))
        # Weighted-only fields are unknown-for-format on /1 and /2.
        for gate in gates[:2]:
            data = gate.to_dict()
            for key in ("weighted_scores", "calibration_weights"):
                with self.subTest(format=data["format"], field=key):
                    with self.assertRaisesRegex(ValueError, repr(key)):
                        Gate.from_dict(dict(data, **{key: []}))

    def test_cli_unknown_field_exits_1_with_empty_stdout(self):
        bad = dict(self._valid(), bogus_field=123)
        for argv in (["decide", "--score", "0.97"], ["inspect"]):
            with self.subTest(cmd=argv[0]):
                code, out, err = self._cli(argv, bad)
                self.assertEqual(code, 1)
                self.assertEqual(out, "")
                self.assertIn("error:", err)
                self.assertIn("'bogus_field'", err)
                self.assertNotIn("Traceback", err)

    def test_null_qhat_needs_calibration_too_small_for_alpha(self):
        # Converse of the finite-qhat check: at or above
        # ceil(1/alpha) - 1 records calibration always writes a
        # finite threshold, so a null (always-abstain) qhat there is
        # a hand-edit or corruption.
        data = self._valid()  # alpha=0.1, n=200, minimum n is 9
        for bad_n in (9, 200):
            bad = dict(data, n_calibration=bad_n, qhat=None, tau=None,
                       calibration_stats={})
            with self.subTest(n_calibration=bad_n):
                with self.assertRaisesRegex(
                    ValueError, "'qhat'.*'n_calibration'.*'alpha'"
                ):
                    Gate.from_dict(bad)
        # Controls: below the minimum a null qhat still loads and
        # always abstains; at the boundary a finite qhat loads.
        small = dict(data, n_calibration=8, qhat=None, tau=None,
                     calibration_stats={})
        self.assertTrue(math.isinf(Gate.from_dict(small).qhat))
        tiny = calibrate(
            [{"score": 0.9, "correct": True}] * 3, alpha=0.1
        ).to_dict()
        self.assertIsNone(tiny["qhat"])
        self.assertEqual(
            Gate.from_dict(tiny).decide_record({"score": 0.99})["decision"],
            "abstain",
        )
        boundary = dict(data, n_calibration=9, calibration_stats={})
        self.assertEqual(Gate.from_dict(boundary).n_calibration, 9)
        # Mondrian mirror: pooled null on /2, and null per-label
        # entries whose per-label counts guarantee finite thresholds.
        mondrian = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 100
            + [{"probs": {"A": 0.1, "B": 0.9}, "label": "B"}] * 100,
            alpha=0.1,
            class_conditional=True,
        ).to_dict()
        with self.assertRaisesRegex(ValueError, "'qhat'"):
            Gate.from_dict(dict(mondrian, qhat=None, tau=None))
        for null_labels in ({"A": None, "B": mondrian["per_label_qhat"]["B"]},
                            {"A": None, "B": None}):
            bad = dict(mondrian, per_label_qhat=null_labels)
            with self.subTest(per_label_qhat=null_labels):
                with self.assertRaisesRegex(
                    ValueError, "'per_label_qhat'.*'A'.*'per_label_n'"
                ):
                    Gate.from_dict(bad)
        # A label with too few records keeps its null threshold and
        # loads, alongside a finite pooled and per-label threshold.
        sparse = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 100
            + [{"probs": {"A": 0.1, "B": 0.9}, "label": "B"}] * 3,
            alpha=0.1,
            class_conditional=True,
        ).to_dict()
        self.assertIsNone(sparse["per_label_qhat"]["B"])
        self.assertTrue(math.isinf(Gate.from_dict(sparse).per_label_qhat["B"]))
        # Weighted /3 gates keep qhat/tau null at any size by design.
        weighted = calibrate(
            [{"score": i / 200, "correct": True, "weight": 1}
             for i in range(1, 201)],
            alpha=0.1,
            weighted=True,
        ).to_dict()
        self.assertEqual(
            (weighted["qhat"], weighted["tau"], weighted["n_calibration"]),
            (None, None, 200),
        )
        # Valid gates of each format round-trip unchanged.
        for valid in (data, mondrian, weighted):
            with self.subTest(format=valid["format"]):
                self.assertEqual(Gate.from_dict(valid).to_dict(), valid)

    def test_cli_null_qhat_exits_1_with_empty_stdout(self):
        pooled = dict(self._valid(), qhat=None, tau=None)
        mondrian = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 100
            + [{"probs": {"A": 0.1, "B": 0.9}, "label": "B"}] * 100,
            alpha=0.1,
            class_conditional=True,
        ).to_dict()
        per_label = dict(mondrian, per_label_qhat={"A": None, "B": None})
        cases = (
            (pooled, "'qhat'", ["decide", "--score", "0.99"]),
            (pooled, "'qhat'", ["inspect"]),
            (per_label, "'per_label_qhat'", ["inspect"]),
        )
        for bad, field, argv in cases:
            with self.subTest(field=field, cmd=argv[0]):
                code, out, err = self._cli(argv, bad)
                self.assertEqual(code, 1)
                self.assertEqual(out, "")
                self.assertIn("error:", err)
                self.assertIn(field, err)
                self.assertNotIn("Traceback", err)

    def test_cli_bad_gate_exits_1_with_empty_stdout(self):
        bad_alpha = self._valid()
        bad_alpha["alpha"] = "x"
        for gate_data in ({"format": "conformal-gate/1"}, bad_alpha):
            for argv in (["decide", "--score", "0.97"], ["inspect"]):
                with self.subTest(argv=argv[0], gate=sorted(gate_data)[:2]):
                    code, out, err = self._cli(argv, gate_data)
                    self.assertEqual(code, 1)
                    self.assertEqual(out, "")
                    self.assertIn("error:", err)
                    self.assertNotIn("Traceback", err)


class DemoCLITests(unittest.TestCase):
    def test_demo_json_output(self):
        result = subprocess.run(
            [sys.executable, "-m", "conformal_gate", "demo", "--json"],
            cwd=os.path.join(os.path.dirname(__file__), ".."),
            capture_output=True, text=True, check=True,
        )
        payload = json.loads(result.stdout)
        self.assertIs(payload["simulated"], True)
        self.assertEqual(payload["alpha"], 0.1)
        self.assertEqual(payload["n"], 400)
        expected = calibrate(simulated_judge_records(400, seed=7), alpha=0.1).evaluate(
            simulated_judge_records(400, seed=8)
        )
        for key in ("coverage", "emit_rate", "selective_error", "marginal_emitted_error"):
            self.assertGreaterEqual(payload[key], 0)
            self.assertLessEqual(payload[key], 1)
            self.assertEqual(payload[key], expected[key])
        self.assertEqual(result.stderr, "")

    def test_demo_default_text_output(self):
        result = subprocess.run(
            [sys.executable, "-m", "conformal_gate", "demo"],
            cwd=os.path.join(os.path.dirname(__file__), ".."),
            capture_output=True, text=True, check=True,
        )
        self.assertIn("simulated judge scores, no real model", result.stdout)
        self.assertIn("held-out simulated n=400: coverage=", result.stdout)
        self.assertIn("shift check on a degraded simulated judge", result.stdout)
        with self.assertRaises(json.JSONDecodeError):
            json.loads(result.stdout)
        self.assertEqual(result.stderr, "")

    def _run_demo(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "conformal_gate", "demo", *args],
            cwd=os.path.join(os.path.dirname(__file__), ".."),
            capture_output=True, text=True,
        )

    def test_demo_custom_parameters(self):
        args = ("--alpha", "0.2", "--seed", "31", "--n", "70", "--json")
        result = self._run_demo(*args)
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        payload = json.loads(result.stdout)
        expected = calibrate(simulated_judge_records(70, seed=31), alpha=0.2).evaluate(
            simulated_judge_records(70, seed=32)
        )
        self.assertEqual(payload["alpha"], 0.2)
        self.assertEqual(payload["n"], 70)
        for key in ("coverage", "emit_rate", "selective_error", "marginal_emitted_error"):
            self.assertEqual(payload[key], expected[key])
        self.assertEqual(result.stdout, self._run_demo(*args).stdout)

    def test_demo_small_split_without_emissions(self):
        result = self._run_demo("--n", "1")
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertIn("selective_error=n/a", result.stdout)

    def test_demo_invalid_parameters(self):
        for flag, value in (("--alpha", "nan"), ("--alpha", "1"), ("--n", "0")):
            with self.subTest(flag=flag, value=value):
                result = self._run_demo(flag, value)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, "")
                self.assertIn(flag, result.stderr)


class ProbsLabelValidationTests(unittest.TestCase):
    def test_rejects_empty_whitespace_and_padded_probs_keys(self):
        for bad_label in ("", " ", "\t", " A", "A ", " A ", "\nA"):
            record = {"probs": {bad_label: 0.9, "B": 0.1}, "label": bad_label}
            with self.subTest(bad_label=bad_label):
                with self.assertRaises(ValueError) as ctx:
                    normalize_record(record)
                self.assertIn(repr(bad_label), str(ctx.exception))

                with self.assertRaises(ValueError) as cal_ctx:
                    calibrate([record] * 20)
                self.assertIn(repr(bad_label), str(cal_ctx.exception))

    def test_rejects_empty_whitespace_and_padded_true_label(self):
        for bad_label in ("", " ", "\t", " A", "A "):
            record = {"probs": {"A": 0.9, "B": 0.1}, "label": bad_label}
            with self.subTest(bad_label=bad_label):
                with self.assertRaises(ValueError) as ctx:
                    normalize_record(record)
                self.assertIn(repr(bad_label), str(ctx.exception))

                with self.assertRaises(ValueError) as cal_ctx:
                    calibrate([record] * 20)
                self.assertIn(repr(bad_label), str(cal_ctx.exception))

    def test_controls_ordinary_labels_score_mode_and_csv_trimming(self):
        # Ordinary probs labels calibrate and round-trip cleanly.
        probs_gate = calibrate(
            [{"probs": {"A": 0.9, "B": 0.1}, "label": "A"}] * 20, alpha=0.1
        )
        reloaded = Gate.from_dict(json.loads(json.dumps(probs_gate.to_dict())))
        self.assertEqual(reloaded.labels, ["A", "B"])

        # Score mode is unaffected.
        score_gate = calibrate(
            [{"score": 0.9, "correct": True}] * 20, alpha=0.1
        )
        reloaded_score = Gate.from_dict(json.loads(json.dumps(score_gate.to_dict())))
        self.assertEqual(reloaded_score.labels, ["correct", "incorrect"])

        # CSV p_<label> trimming behavior is preserved.
        csv_text = "p_ A ,p_ B ,label\n" + "0.9,0.1,A\n" * 20
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as tmp:
            tmp.write(csv_text)
            tmp_path = tmp.name
        try:
            records = load_records(tmp_path)
            csv_gate = calibrate(records, alpha=0.1)
            reloaded_csv = Gate.from_dict(json.loads(json.dumps(csv_gate.to_dict())))
            self.assertEqual(reloaded_csv.labels, ["A", "B"])
        finally:
            os.unlink(tmp_path)


if __name__ == "__main__":
    unittest.main()
