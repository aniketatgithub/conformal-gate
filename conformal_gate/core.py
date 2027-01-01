"""Split-conformal abstention gate.

Method: least-ambiguous-classifier (LAC) split conformal prediction
(Sadinle, Lei & Wasserman, 2019). Nonconformity of a calibration record
is ``1 - p(true label)``. The gate threshold is the finite-sample
corrected ``1 - alpha`` quantile of those scores; at decision time the
prediction set is every label with ``p(label) >= 1 - qhat``. The gate
emits only when that set is a singleton (in score mode: only when it is
exactly ``{correct}``) and abstains otherwise.

Guarantee, stated exactly: if calibration and future records are
exchangeable (same distribution, no shift), then marginally
``P(true label in prediction set) >= 1 - alpha``, and therefore
``P(emit a wrong answer) <= alpha`` over all inputs. It is NOT a bound
on the error rate among emitted answers only, and distribution shift
voids it. ``check_shift`` exists to warn about the second part; it is a
heuristic, not a guarantee.

Opt-in Mondrian (class-conditional) calibration
(``calibrate(..., class_conditional=True)``, probs mode only) computes
a separate quantile per true label, so the coverage statement holds
conditional on each label instead of only on average across labels --
a rare, hard label can no longer hide under a majority label's easy
coverage. The price is statistical: each label's threshold is only as
stable as that label's own calibration count, so rare labels get
coarse (or, when too few, infinite / always-abstain) thresholds.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import sys
from dataclasses import dataclass, field

SCORE_LABELS = ("correct", "incorrect")


def _validate_prob(value, what="probability"):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number, got {value!r}")
    if math.isnan(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{what} must be in [0, 1], got {value!r}")
    return float(value)


def normalize_record(record, *, require_label=True):
    """Return (mode, probs dict, true label or None) for one record.

    Score mode:  {"score": p_answer_is_correct, "correct": bool}
    Probs mode:  {"probs": {"A": 0.7, "B": 0.3}, "label": "A"}
    Unlabelled records (for decide / shift checks) may omit the label.
    """
    if not isinstance(record, dict):
        raise ValueError(f"record must be an object, got {record!r}")
    if "score" in record:
        score = _validate_prob(record["score"], "score")
        probs = {"correct": score, "incorrect": 1.0 - score}
        label = None
        if "correct" in record:
            if not isinstance(record["correct"], bool):
                raise ValueError(f"'correct' must be true/false, got {record['correct']!r}")
            label = "correct" if record["correct"] else "incorrect"
        elif require_label:
            raise ValueError("labelled score record needs 'correct': true/false")
        return "score", probs, label
    if "probs" in record:
        raw = record["probs"]
        if not isinstance(raw, dict) or not raw:
            raise ValueError("'probs' must be a non-empty object of label -> probability")
        probs = {}
        for k, v in raw.items():
            key = str(k)
            if not key or key != key.strip():
                raise ValueError(
                    f"probs label must be a non-empty, unpadded string, got {key!r}"
                )
            if key in probs:
                raise ValueError(f"duplicate probs label {key!r} after string conversion")
            if not _is_number(v) or not math.isfinite(v) or v < 0:
                raise ValueError(
                    f"probs[{key!r}] must be a finite non-negative number, got {v!r}"
                )
            probs[key] = float(v)
        total = sum(probs.values())
        if total <= 0:
            raise ValueError("'probs' must not sum to zero")
        if math.isinf(total):
            # Rescale only on overflow to preserve rounding for finite sums.
            scale = max(probs.values())
            probs = {k: v / scale for k, v in probs.items()}
            total = sum(probs.values())
        # Tolerate unnormalised scores by normalising; the conformal
        # argument only needs the same transform at calibration and
        # decision time, which this function guarantees.
        probs = {k: v / total for k, v in probs.items()}
        label = record.get("label")
        if label is not None:
            label = str(label)
            if not label or label != label.strip():
                raise ValueError(
                    f"label must be a non-empty, unpadded string, got {label!r}"
                )
            if label not in probs:
                raise ValueError(f"label {label!r} not present in probs {sorted(probs)}")
        elif require_label:
            raise ValueError("labelled probs record needs 'label'")
        return "probs", probs, label
    raise ValueError("record needs either 'score' or 'probs'")


def conformal_quantile(nonconformity, alpha):
    """Finite-sample corrected quantile; math.inf if n is too small."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    raw = list(nonconformity)
    if not raw:
        raise ValueError("calibration set is empty")
    for s in raw:
        if (
            isinstance(s, bool)
            or not isinstance(s, (int, float))
            or not math.isfinite(s)
            or not 0 <= s <= 1
        ):
            raise ValueError(
                f"nonconformity scores must be finite and in [0, 1], got {s!r}"
            )
    scores = sorted(raw)
    n = len(scores)
    rank = math.ceil((n + 1) * (1.0 - alpha))  # 1-based rank
    if rank > n:
        return math.inf
    return scores[rank - 1]


def weighted_conformal_quantile(nonconformity, weights, alpha, test_weight):
    """Weighted split-conformal quantile with test mass at positive infinity.

    Weights are known target/source covariate density ratios on a common
    scale. The test ratio must be positive. This primitive does not itself
    establish that the supplied ratios or covariate-shift assumptions hold.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    scores = list(nonconformity)
    weights = list(weights)
    if not scores or len(scores) != len(weights):
        raise ValueError("scores and weights must be nonempty and have equal length")

    def finite_number(value):
        return (not isinstance(value, bool)
                and isinstance(value, (int, float))
                and math.isfinite(value))

    if any(not finite_number(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError("nonconformity scores must be finite and in [0, 1]")
    if any(not finite_number(w) or w < 0 for w in weights):
        raise ValueError("calibration weights must be finite and nonnegative")
    if not finite_number(test_weight) or test_weight <= 0:
        raise ValueError("test weight must be finite and positive")
    if not any(weights):
        raise ValueError("total calibration weight must be positive")

    # Match the existing finite-sample rank exactly in the uniform case,
    # including its floating-point rounding at integer rank boundaries.
    if all(w == test_weight for w in weights):
        return conformal_quantile(scores, alpha)

    # Use exact rational arithmetic on the supplied numeric values: avoid
    # overflow of finite weights and avoid rounding a near-boundary CDF
    # upward, which could select a threshold smaller than the required one.
    from fractions import Fraction

    pairs = sorted((s, Fraction(w)) for s, w in zip(scores, weights) if w > 0)
    total = sum(w for _, w in pairs) + Fraction(test_weight)
    target = (1 - Fraction(alpha)) * total
    cumulative = Fraction(0)
    for score, weight in pairs:
        cumulative += weight
        if cumulative >= target:
            return score
    return math.inf


def _quantiles(values, points=101):
    ordered = sorted(values)
    out = []
    for i in range(points):
        pos = (len(ordered) - 1) * i / (points - 1)
        lo, hi = math.floor(pos), math.ceil(pos)
        out.append(ordered[lo] if lo == hi else ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))
    return out


def _check_coverage_bounds(where, coverage, emit, selective, abstain):
    """Reject a coverage that the emit numbers rule out (#71).

    evaluate() counts a record as covered when its true label is in the
    prediction set: every emitted-correct record is covered, no
    emitted-wrong one is, and an abstained one may or may not be. So
    emit * (1 - selective) <= coverage <= emit * (1 - selective) + abstain,
    with the lower bound 0 when nothing emitted (selective null). Each
    stored rate is rounded to 6 decimals, hence the slack.
    """
    floor = 0.0 if selective is None or emit == 0 else emit * (1 - selective)
    ceiling = floor + abstain
    if coverage < floor - _BOUND_SLACK or coverage > ceiling + _BOUND_SLACK:
        raise ValueError(
            f"gate field 'calibration_stats'{where} 'coverage' "
            f"({coverage!r}) is outside what 'emit_rate' and "
            f"'selective_error' allow: [{round(floor, 6)!r}, "
            f"{round(ceiling, 6)!r}] (emitted-correct records are always "
            "covered, emitted-wrong ones never)"
        )


# Three 6-decimal rounded rates feed each coverage bound.
_BOUND_SLACK = 3e-6


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_calibration_stats(stats, labels, alpha, n_calibration):
    """Check the in-sample stats block calibrate writes via evaluate().

    Absent/empty stays valid (weighted gates carry no in-sample
    stats); anything present must use evaluate()'s keys with finite,
    in-range values, since inspect surfaces these numbers as the
    gate's calibration record. calibrate evaluates the calibration
    records themselves, so stats alpha/n always equal the gate's own
    alpha/n_calibration; a mismatch is a hand-edit.
    """
    rate_keys = (
        "coverage", "emit_rate", "abstain_rate", "marginal_emitted_error",
    )
    known = {"n", "alpha", "selective_error", "mean_prediction_set_size",
             "per_label", *rate_keys}
    unknown = sorted(set(stats) - known, key=repr)
    if unknown:
        raise ValueError(
            "gate field 'calibration_stats' has unknown key(s): "
            + ", ".join(repr(key) for key in unknown)
        )

    def check_rate(where, key, value, *, nullable=False):
        if nullable and value is None:
            return
        if not (_is_number(value) and math.isfinite(value)) or not 0 <= value <= 1:
            raise ValueError(
                f"gate field 'calibration_stats'{where} {key!r} must be "
                f"{'null or ' if nullable else ''}a number in [0, 1], "
                f"got {value!r}"
            )

    def check_count(where, value):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(
                f"gate field 'calibration_stats'{where} 'n' must be a "
                f"positive integer, got {value!r}"
            )

    if "n" in stats:
        check_count("", stats["n"])
        if stats["n"] != n_calibration:
            raise ValueError(
                "gate field 'calibration_stats' 'n' "
                f"({stats['n']!r}) is inconsistent with 'n_calibration' "
                f"({n_calibration!r})"
            )
    if "alpha" in stats:
        stats_alpha = stats["alpha"]
        if (
            not (_is_number(stats_alpha) and math.isfinite(stats_alpha))
            or not 0 < stats_alpha < 1
        ):
            raise ValueError(
                "gate field 'calibration_stats' 'alpha' must be a number "
                f"in (0, 1), got {stats_alpha!r}"
            )
        if abs(stats_alpha - alpha) > 1e-9:
            raise ValueError(
                "gate field 'calibration_stats' 'alpha' "
                f"({stats_alpha!r}) is inconsistent with 'alpha' "
                f"({alpha!r})"
            )
    for key in rate_keys:
        if key in stats:
            check_rate("", key, stats[key])
    # evaluate() writes emit_rate/abstain_rate as complementary
    # fractions rounded to 6 decimals, so they sum to 1 within
    # rounding slack; anything wider is a hand-edit.
    if "emit_rate" in stats and "abstain_rate" in stats:
        total = stats["emit_rate"] + stats["abstain_rate"]
        if abs(total - 1.0) > 2e-6:
            raise ValueError(
                "gate field 'calibration_stats' 'emit_rate' + "
                "'abstain_rate' must sum to 1, got "
                f"{stats['emit_rate']!r} + {stats['abstain_rate']!r}"
            )
    if "selective_error" in stats:
        check_rate("", "selective_error", stats["selective_error"], nullable=True)
    # evaluate() writes selective_error as emitted_wrong/emitted
    # (null only when nothing emitted) and marginal_emitted_error as
    # emitted_wrong/n, so marginal == selective * emit_rate within
    # 6-decimal rounding; anything wider is a hand-edit.
    if "selective_error" in stats and "emit_rate" in stats:
        selective = stats["selective_error"]
        emit = stats["emit_rate"]
        if selective is None and emit != 0:
            raise ValueError(
                "gate field 'calibration_stats' 'selective_error' is "
                "null but 'emit_rate' is "
                f"{emit!r} (null only when nothing emitted)"
            )
        if selective is not None and emit == 0:
            raise ValueError(
                "gate field 'calibration_stats' 'selective_error' is "
                f"{selective!r} but 'emit_rate' is 0 "
                "(undefined when nothing emitted)"
            )
        if selective is not None and "marginal_emitted_error" in stats:
            marginal = stats["marginal_emitted_error"]
            if abs(marginal - selective * emit) > 2e-6:
                raise ValueError(
                    "gate field 'calibration_stats' "
                    "'marginal_emitted_error' must equal "
                    "'selective_error' * 'emit_rate', got "
                    f"{marginal!r} vs {selective!r} * {emit!r}"
                )
        if "coverage" in stats:
            _check_coverage_bounds(
                "", stats["coverage"], emit, selective,
                stats.get("abstain_rate", 1 - emit),
            )
    if "mean_prediction_set_size" in stats:
        size = stats["mean_prediction_set_size"]
        if (
            not (_is_number(size) and math.isfinite(size))
            or not 0 <= size <= len(labels)
        ):
            raise ValueError(
                "gate field 'calibration_stats' 'mean_prediction_set_size' "
                f"must be a number in [0, {len(labels)}], got {size!r}"
            )
        if "emit_rate" in stats:
            emit = stats["emit_rate"]
            floor = emit
            ceiling = emit + (1 - emit) * len(labels)
            slack = max(_BOUND_SLACK, (len(labels) + 1) * 1e-6)
            if size < floor - slack or size > ceiling + slack:
                raise ValueError(
                    "gate field 'calibration_stats' "
                    "'mean_prediction_set_size' "
                    f"({size!r}) is outside what 'emit_rate' allows: "
                    f"[{round(floor, 6)!r}, {round(ceiling, 6)!r}] "
                    "(emitted records always have set size 1)"
                )
    if "n" in stats:
        n = stats["n"]
        if 0 < n < 1_000_000:
            for key in ("coverage", "emit_rate", "abstain_rate", "marginal_emitted_error"):
                if key in stats and not _has_integer_count(n, n, stats[key]):
                    raise ValueError(
                        f"gate field 'calibration_stats' '{key}' "
                        f"({stats[key]!r}) does not correspond to any integer "
                        f"count at n={n}"
                    )
            if "mean_prediction_set_size" in stats:
                size = stats["mean_prediction_set_size"]
                if not _has_integer_count(n, n * len(labels), size):
                    raise ValueError(
                        "gate field 'calibration_stats' "
                        f"'mean_prediction_set_size' ({size!r}) does not "
                        f"correspond to any integer total at n={n}"
                    )
    per_label = stats.get("per_label", {})
    if not isinstance(per_label, dict):
        raise ValueError(
            "gate field 'calibration_stats' 'per_label' must be an object"
        )
    for label, bucket in per_label.items():
        if label not in labels:
            raise ValueError(
                "gate field 'calibration_stats' 'per_label' key "
                f"{label!r} is not one of the gate 'labels'"
            )
        if not isinstance(bucket, dict):
            raise ValueError(
                "gate field 'calibration_stats' 'per_label' entry "
                f"{label!r} must be an object"
            )
        bucket_known = {"n", "coverage", "emit_rate", "selective_error"}
        bucket_unknown = sorted(set(bucket) - bucket_known, key=repr)
        if bucket_unknown:
            raise ValueError(
                "gate field 'calibration_stats' 'per_label' entry "
                f"{label!r} has unknown key(s): "
                + ", ".join(repr(key) for key in bucket_unknown)
            )
        if "n" in bucket:
            check_count(f" 'per_label' entry {label!r}", bucket["n"])
        for key in ("coverage", "emit_rate"):
            if key in bucket:
                check_rate(f" 'per_label' entry {label!r}", key, bucket[key])
        if "selective_error" in bucket:
            check_rate(
                f" 'per_label' entry {label!r}", "selective_error",
                bucket["selective_error"], nullable=True,
            )
        # Same invariant as the top level, per bucket: evaluate()
        # writes bucket selective_error as emitted_wrong/emitted for
        # that label, null only when the bucket emitted nothing.
        if "selective_error" in bucket and "emit_rate" in bucket:
            selective = bucket["selective_error"]
            emit = bucket["emit_rate"]
            if selective is None and emit != 0:
                raise ValueError(
                    "gate field 'calibration_stats' 'per_label' entry "
                    f"{label!r} 'selective_error' is null but "
                    f"'emit_rate' is {emit!r} "
                    "(null only when nothing emitted)"
                )
            if selective is not None and emit == 0:
                raise ValueError(
                    "gate field 'calibration_stats' 'per_label' entry "
                    f"{label!r} 'selective_error' is {selective!r} "
                    "but 'emit_rate' is 0 "
                    "(undefined when nothing emitted)"
                )
            if "coverage" in bucket:
                _check_coverage_bounds(
                    f" 'per_label' entry {label!r}", bucket["coverage"],
                    emit, selective, 1 - emit,
                )
        if "n" in bucket:
            bucket_n = bucket["n"]
            if 0 < bucket_n < 1_000_000:
                for key in ("coverage", "emit_rate"):
                    if key in bucket and not _has_integer_count(bucket_n, bucket_n, bucket[key]):
                        raise ValueError(
                            "gate field 'calibration_stats' 'per_label' entry "
                            f"{label!r} '{key}' ({bucket[key]!r}) does not "
                            f"correspond to any integer count at n={bucket_n}"
                        )
                if (
                    "selective_error" in bucket
                    and bucket["selective_error"] is not None
                    and "emit_rate" in bucket
                ):
                    emitted = _count_from_rate(bucket_n, bucket["emit_rate"])
                    if emitted is not None and not _has_integer_count(
                        emitted, emitted, bucket["selective_error"]
                    ):
                        raise ValueError(
                            "gate field 'calibration_stats' 'per_label' entry "
                            f"{label!r} 'selective_error' "
                            f"({bucket['selective_error']!r}) does not "
                            f"correspond to any integer count at "
                            f"emitted={emitted}"
                        )
    # evaluate() groups calibration records by true label, so bucket
    # counts always sum to stats n; a missing label bucket is
    # legitimate (score mode may carry only "correct"), the sum is
    # the invariant.
    if (
        "n" in stats
        and per_label
        and all("n" in bucket for bucket in per_label.values())
    ):
        per_label_total = sum(bucket["n"] for bucket in per_label.values())
        if per_label_total != stats["n"]:
            raise ValueError(
                "gate field 'calibration_stats' 'per_label' counts "
                f"must sum to 'calibration_stats' 'n' ({stats['n']}), "
                f"got {per_label_total}"
            )
        # evaluate() writes top-level emit_rate as emitted/n and each
        # bucket's emit_rate as bucket_emitted/bucket_n over the same
        # records, so the n-weighted average of bucket emit rates
        # equals the top-level emit_rate within 6-decimal rounding.
        if (
            "emit_rate" in stats
            and stats["n"] > 0
            and all("emit_rate" in bucket for bucket in per_label.values())
        ):
            weighted_emit = (
                sum(
                    bucket["n"] * bucket["emit_rate"]
                    for bucket in per_label.values()
                )
                / stats["n"]
            )
            if abs(weighted_emit - stats["emit_rate"]) > 2e-6:
                raise ValueError(
                    "gate field 'calibration_stats' 'per_label' n-weighted "
                    f"'emit_rate' ({weighted_emit:.6f}) must match top-level "
                    f"'emit_rate' ({stats['emit_rate']!r})"
                )
        # Same reconciliation for coverage: evaluate() writes
        # top-level coverage as covered/n and each bucket's coverage
        # as bucket_covered/bucket_n over the same records.
        if (
            "coverage" in stats
            and stats["n"] > 0
            and all("coverage" in bucket for bucket in per_label.values())
        ):
            weighted_coverage = (
                sum(
                    bucket["n"] * bucket["coverage"]
                    for bucket in per_label.values()
                )
                / stats["n"]
            )
            if abs(weighted_coverage - stats["coverage"]) > 2e-6:
                raise ValueError(
                    "gate field 'calibration_stats' 'per_label' n-weighted "
                    f"'coverage' ({weighted_coverage:.6f}) must match "
                    f"top-level 'coverage' ({stats['coverage']!r})"
                )
    # evaluate() writes top-level selective_error as
    # emitted_wrong/emitted and each bucket's as
    # bucket_emitted_wrong/bucket_emitted over the same records, so the
    # emitted-weighted average of bucket selective_error values
    # (weights n * emit_rate) equals the top-level value. The counts
    # are rebuilt from the 6-decimal rates, which is exact while they
    # round-trip; with a very large bucket where they don't, nothing
    # is claimed.
    if (
        per_label
        and stats.get("selective_error") is not None
        and stats.get("emit_rate")  # the top level emitted something
        and all(
            {"n", "emit_rate", "selective_error"} <= set(bucket)
            for bucket in per_label.values()
        )
    ):
        emitted_total = wrong_total = 0
        for bucket in per_label.values():
            emitted = _count_from_rate(bucket["n"], bucket["emit_rate"])
            if emitted is None:
                break
            wrong = 0
            if emitted:
                if bucket["selective_error"] is None:
                    break
                wrong = _count_from_rate(emitted, bucket["selective_error"])
                if wrong is None:
                    break
            emitted_total += emitted
            wrong_total += wrong
        else:
            if emitted_total:
                weighted_selective = round(wrong_total / emitted_total, 6)
                if abs(weighted_selective - stats["selective_error"]) > 1e-9:
                    raise ValueError(
                        "gate field 'calibration_stats' 'per_label' "
                        "emitted-weighted 'selective_error' "
                        f"({weighted_selective:.6f}) must match top-level "
                        f"'selective_error' ({stats['selective_error']!r})"
                    )


def _has_integer_count(total, max_count, value):
    """True when an integer count in [0, max_count] rounds to value at 6 decimals.

    For totals >= 1_000_000 more than one integer can share the same 6-decimal
    value, so return True rather than making a false claim.
    """
    if total >= 1_000_000:
        return True
    if not total:
        return value == 0
    guess = round(total * value)
    return any(
        0 <= count <= max_count and round(count / total, 6) == value
        for count in (guess - 1, guess, guess + 1)
    )


def _count_from_rate(total, rate):
    """The one integer count c with round(c / total, 6) == rate, else None.

    calibrate writes rates rounded to 6 decimals; for totals below a
    million exactly one count rounds back to the stored rate. Returns
    None when no count or more than one count fits.
    """
    if not total:
        return 0 if rate == 0 else None
    guess = round(total * rate)
    fits = [
        count for count in (guess - 1, guess, guess + 1)
        if 0 <= count <= total and round(count / total, 6) == rate
    ]
    return fits[0] if len(fits) == 1 else None


def _validate_gate_fields(data):
    """Check required gate fields and their basic types.

    Raises ``ValueError`` naming the offending field, so a truncated or
    hand-edited gate file fails like any other bad gate (``error: ...``,
    exit 1) instead of with a ``KeyError`` traceback or a string
    threshold that only breaks later.
    """
    # calibrate never writes fields outside the format's set, so an
    # unknown top-level key is a hand-edit or corruption: a typo'd
    # extra key like 'tau2' would otherwise load clean and decide as
    # if it were not there. The weighted-only fields are known only
    # on /3; a /1 or /2 gate carrying them is unknown-for-format,
    # since those formats never apply them.
    known = {
        "format", "alpha", "n_calibration", "qhat", "tau", "mode",
        "labels", "calibration_top_prob_mean",
        "calibration_top_prob_quantiles", "calibration_stats",
        "warnings", "class_conditional", "per_label_qhat",
        "per_label_n",
    }
    if data.get("format") == "conformal-gate/3":
        known.update(("weighted_scores", "calibration_weights"))
    unknown = sorted(set(data) - known, key=repr)
    if unknown:
        raise ValueError(
            f"gate has unknown field(s) for format "
            f"{data.get('format')!r}: "
            + ", ".join(repr(key) for key in unknown)
        )
    for key in ("alpha", "n_calibration", "qhat", "mode", "labels",
                "calibration_top_prob_mean", "calibration_top_prob_quantiles"):
        if key not in data:
            raise ValueError(f"gate is missing required field {key!r}")
    alpha = data["alpha"]
    if not _is_number(alpha) or not 0 < alpha < 1:
        raise ValueError(f"gate field 'alpha' must be a number in (0, 1), got {alpha!r}")
    n = data["n_calibration"]
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError(f"gate field 'n_calibration' must be a non-negative integer, got {n!r}")
    # Infinite qhat is stored as null; a literal NaN/Infinity in the
    # file (which Python's json accepts) is a hand-edit error, and NaN
    # comparisons are always false, so it must fail here, not decide.
    if data["qhat"] is not None and not (_is_number(data["qhat"]) and math.isfinite(data["qhat"])):
        raise ValueError(f"gate field 'qhat' must be null or a finite number, got {data['qhat']!r}")
    if data["qhat"] is not None and not 0 <= data["qhat"] <= 1:
        # qhat is a quantile of 1 - p(label): outside [0, 1] the entry
        # threshold 1 - qhat admits everything or nothing.
        raise ValueError(f"gate field 'qhat' must be in [0, 1], got {data['qhat']!r}")
    if "tau" in data and data["tau"] is not None:
        tau = data["tau"]
        if not (_is_number(tau) and math.isfinite(tau)):
            raise ValueError(
                f"gate field 'tau' must be null or a finite number, got {tau!r}"
            )
        if data["qhat"] is None:
            raise ValueError(
                f"gate field 'tau' must be null when 'qhat' is null, got {tau!r}"
            )
        expected_tau = 1.0 - data["qhat"]
        # calibrate writes tau = 1 - qhat (rounded to 6dp in some files);
        # reject anything outside that rounding tolerance so a hand-edited
        # tau cannot silently disagree with the threshold decide applies.
        if abs(tau - expected_tau) > 1e-6:
            raise ValueError(
                f"gate field 'tau' ({tau!r}) is inconsistent with "
                f"'qhat' ({data['qhat']!r}); expected {round(expected_tau, 6)!r}"
            )
    if data["mode"] not in ("score", "probs"):
        raise ValueError(f"gate field 'mode' must be 'score' or 'probs', got {data['mode']!r}")
    if not isinstance(data["labels"], list):
        raise ValueError("gate field 'labels' must be a list")
    if not data["labels"]:
        raise ValueError("gate field 'labels' must be non-empty")
    seen_labels = set()
    for index, label in enumerate(data["labels"]):
        if not isinstance(label, str):
            raise ValueError(f"gate field 'labels' entries must be strings, got {label!r}")
        if not label or label != label.strip():
            raise ValueError(
                f"gate field 'labels' entry {index} must be a non-empty, "
                f"unpadded string, got {label!r}"
            )
        if label in seen_labels:
            raise ValueError(f"gate field 'labels' contains duplicate label {label!r}")
        seen_labels.add(label)
    if data["mode"] == "score" and data["labels"] != list(SCORE_LABELS):
        # Score mode always calibrates over correct/incorrect; any
        # other label list is a hand-edit, and decide would emit a
        # label the gate does not list.
        raise ValueError(
            "gate field 'labels' must be ['correct', 'incorrect'] "
            f"when 'mode' is 'score', got {data['labels']!r}"
        )
    mean = data["calibration_top_prob_mean"]
    if not (_is_number(mean) and math.isfinite(mean)):
        raise ValueError(f"gate field 'calibration_top_prob_mean' must be a finite number, got {mean!r}")
    if not 0 <= mean <= 1:
        # Both are statistics of top-label probabilities; outside [0, 1]
        # the shift check compares live values against a corrupted baseline.
        raise ValueError(f"gate field 'calibration_top_prob_mean' must be in [0, 1], got {mean!r}")
    quantiles = data["calibration_top_prob_quantiles"]
    if not isinstance(quantiles, list) or not all(
        _is_number(q) and math.isfinite(q) for q in quantiles
    ):
        raise ValueError(
            "gate field 'calibration_top_prob_quantiles' must be a list of finite numbers"
        )
    for index, q in enumerate(quantiles):
        if not 0 <= q <= 1:
            raise ValueError(
                f"gate field 'calibration_top_prob_quantiles' entry {index} must be "
                f"in [0, 1], got {q!r}"
            )
    if len(quantiles) != 101:
        # Written as 101 points, 0%..100%; any other length is a
        # truncation/hand-edit that corrupts the shift comparison.
        raise ValueError(
            "gate field 'calibration_top_prob_quantiles' must have exactly "
            f"101 entries (0%..100%), got {len(quantiles)}"
        )
    for index in range(1, len(quantiles)):
        if quantiles[index] < quantiles[index - 1]:
            raise ValueError(
                "gate field 'calibration_top_prob_quantiles' must be "
                f"non-decreasing; entry {index} ({quantiles[index]!r}) is "
                f"below entry {index - 1} ({quantiles[index - 1]!r})"
            )
    # In score mode top prob = max(score, 1 - score) >= 0.5 = 1/2; in probs
    # mode over k labels the normalised top prob is at least 1/k. Any value
    # below 1 / len(labels) cannot come from calibrate and corrupts check-shift.
    floor = 1.0 / len(data["labels"])
    if quantiles[0] < floor - 1e-9:
        raise ValueError(
            "gate field 'calibration_top_prob_quantiles' entry 0 must be "
            f"at least 1/len(labels) ({floor!r}), got {quantiles[0]!r}"
        )
    if not quantiles[0] - 1e-9 <= mean <= quantiles[-1] + 1e-9:
        # The mean of the calibration top-probs cannot lie outside
        # their own quantile range; outside it is a hand-edit that
        # corrupts the shift check's mean-shift baseline.
        raise ValueError(
            "gate field 'calibration_top_prob_mean' must lie within "
            f"[{quantiles[0]!r}, {quantiles[-1]!r}] (the range of "
            f"'calibration_top_prob_quantiles'), got {mean!r}"
        )
    if not isinstance(data.get("warnings", []), list):
        raise ValueError("gate field 'warnings' must be a list")
    seen_warnings = set()
    for index, warning in enumerate(data.get("warnings", [])):
        if not isinstance(warning, str):
            raise ValueError(f"gate field 'warnings' entries must be strings, got {warning!r}")
        if not warning or warning != warning.strip():
            # calibrate never writes empty or padded warnings, so one
            # here is a hand-edit, the same as a padded label.
            raise ValueError(
                f"gate field 'warnings' entry {index} must be a non-empty, "
                f"unpadded string, got {warning!r}"
            )
        if warning in seen_warnings:
            raise ValueError(f"gate field 'warnings' contains duplicate warning {warning!r}")
        seen_warnings.add(warning)
    for key in ("calibration_stats", "per_label_qhat", "per_label_n"):
        if not isinstance(data.get(key, {}), dict):
            raise ValueError(f"gate field {key!r} must be an object")
    _validate_calibration_stats(
        data.get("calibration_stats", {}), seen_labels,
        data["alpha"], data["n_calibration"],
    )
    for label, qhat in data.get("per_label_qhat", {}).items():
        if qhat is not None and not (_is_number(qhat) and math.isfinite(qhat)):
            raise ValueError(
                f"gate field 'per_label_qhat' entry {label!r} must be null "
                f"or a finite number, got {qhat!r}"
            )
        if qhat is not None and not 0 <= qhat <= 1:
            raise ValueError(
                f"gate field 'per_label_qhat' entry {label!r} must be in "
                f"[0, 1], got {qhat!r}"
            )
    for label, count in data.get("per_label_n", {}).items():
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(
                f"gate field 'per_label_n' entry {label!r} must be a "
                f"non-negative integer, got {count!r}"
            )
    # calibrate can only write a finite threshold when the calibration
    # size supports alpha (conformal_quantile is infinite below
    # ceil(1/alpha) - 1 records). A finite qhat under that size is a
    # hand-edit claiming coverage the calibration set cannot back.
    # The converse holds too: at or above that size the threshold is
    # always finite, so a null (infinite, always-abstain) qhat there
    # is a hand-edit or corruption. Weighted (/3) gates are exempt:
    # they carry no fixed threshold by design, at any size.
    min_n = math.ceil(1.0 / alpha) - 1
    if data["qhat"] is not None and n < min_n:
        raise ValueError(
            f"gate field 'qhat' is finite but 'n_calibration' ({n}) is "
            f"below the minimum {min_n} for 'alpha' ({alpha}); a finite "
            "threshold needs at least ceil(1/alpha) - 1 calibration records"
        )
    if (
        data["qhat"] is None
        and n >= min_n
        and data.get("format") != "conformal-gate/3"
    ):
        raise ValueError(
            f"gate field 'qhat' is null but 'n_calibration' ({n}) is "
            f"at or above the minimum {min_n} for 'alpha' ({alpha}); "
            "calibration at that size always writes a finite threshold"
        )
    for label, qhat in data.get("per_label_qhat", {}).items():
        count = data.get("per_label_n", {}).get(label)
        if qhat is not None and isinstance(count, int) and count < min_n:
            raise ValueError(
                f"gate field 'per_label_qhat' entry {label!r} is finite "
                f"but 'per_label_n' entry {label!r} ({count}) is below "
                f"the minimum {min_n} for 'alpha' ({alpha})"
            )
        if (
            qhat is None
            and isinstance(count, int)
            and count >= min_n
            and data.get("format") == "conformal-gate/2"
        ):
            raise ValueError(
                f"gate field 'per_label_qhat' entry {label!r} is null "
                f"but 'per_label_n' entry {label!r} ({count}) is at or "
                f"above the minimum {min_n} for 'alpha' ({alpha}); "
                "calibration at that size always writes a finite "
                "per-label threshold"
            )
    class_conditional = data.get("class_conditional", False)
    if not isinstance(class_conditional, bool):
        raise ValueError(
            f"gate field 'class_conditional' must be true or false, got {class_conditional!r}"
        )
    if class_conditional != (data.get("format") == "conformal-gate/2"):
        # to_dict writes /2 exactly for class-conditional gates; a
        # mismatch is a hand-edit, and trusting the flag alone would
        # silently apply the pooled threshold to a Mondrian gate.
        expected = "false or absent" if class_conditional else "true"
        raise ValueError(
            f"gate fields 'format' and 'class_conditional' disagree: "
            f"{data.get('format')!r} requires 'class_conditional' {expected}"
        )
    if class_conditional:
        for key in ("per_label_qhat", "per_label_n"):
            actual_keys = set(data.get(key, {}))
            missing = sorted(seen_labels - actual_keys)
            extra = sorted(actual_keys - seen_labels)
            if missing or extra:
                details = []
                if missing:
                    details.append(f"missing {missing!r}")
                if extra:
                    details.append(f"extra {extra!r}")
                raise ValueError(
                    f"gate field {key!r} keys must match 'labels' ({', '.join(details)})"
                )
        # calibrate counts each record once under its true label, so
        # the per-label counts sum to n_calibration; anything else is
        # a hand-edit, and inflated counts can make an under-supported
        # per-label threshold look backed.
        per_label_total = sum(data.get("per_label_n", {}).values())
        if per_label_total != n:
            raise ValueError(
                f"gate field 'per_label_n' values must sum to "
                f"'n_calibration' ({n}), got {per_label_total}"
            )
    else:
        # Pooled (/1) and weighted (/3) gates never apply per-label
        # thresholds in prediction_set, so carrying non-empty per-label
        # fields is a hand-edit or mis-merge that can look
        # class-conditional while deciding pooled.
        for key in ("per_label_qhat", "per_label_n"):
            if data.get(key):
                raise ValueError(
                    f"gate field {key!r} must be empty when "
                    "'class_conditional' is false"
                )


@dataclass
class Gate:
    alpha: float
    n_calibration: int
    qhat: float  # may be math.inf when calibration is too small for alpha
    mode: str  # "score" or "probs"
    labels: list
    calibration_top_prob_mean: float
    calibration_top_prob_quantiles: list  # 101 points, 0%..100%
    calibration_stats: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    class_conditional: bool = False
    per_label_qhat: dict = field(default_factory=dict)  # label -> qhat (may be inf)
    per_label_n: dict = field(default_factory=dict)  # label -> calibration count

    weighted_scores: list | None = None
    calibration_weights: list | None = None

    @property
    def weighted(self):
        return self.weighted_scores is not None

    def threshold(self, test_weight=None):
        if self.weighted:
            return weighted_conformal_quantile(
                self.weighted_scores, self.calibration_weights, self.alpha, test_weight
            )
        if test_weight is not None:
            raise ValueError("test weight requires a weighted gate")
        return self.qhat

    @property
    def tau(self):
        """Minimum probability for a label to enter the prediction set.

        Marginal threshold; under class-conditional calibration each
        label has its own (see ``per_label_tau``) and this is reported
        only as the pooled reference value.
        """
        return 1.0 - self.qhat  # -inf when qhat is inf: everything enters

    def per_label_tau(self):
        """Per-label entry thresholds (None where qhat is infinite)."""
        return {
            label: None if math.isinf(qhat) else round(1.0 - qhat, 6)
            for label, qhat in sorted(self.per_label_qhat.items())
        }

    def prediction_set(self, probs, test_weight=None):
        ordered = sorted(probs.items(), key=lambda kv: -kv[1])
        if not self.class_conditional:
            qhat = self.threshold(test_weight)
            if self.weighted:
                return [label for label, p in ordered if 1.0 - p <= qhat]
            return [label for label, p in ordered if p >= self.tau]
        if test_weight is not None:
            raise ValueError("test weight requires a weighted gate")
        # A label with no (or too few) calibration records has an
        # infinite qhat: it can never be ruled out, so it always enters
        # the set and forces an abstention. That is the honest answer
        # for a label the calibration set cannot speak about.
        return [
            label
            for label, p in ordered
            if p >= 1.0 - self.per_label_qhat.get(label, math.inf)
        ]

    def decide_record(self, record):
        mode, probs, _ = normalize_record(record, require_label=False)
        if mode != self.mode:
            raise ValueError(f"gate was calibrated in {self.mode!r} mode, record is {mode!r} mode")
        test_weight = record.get("weight") if self.weighted else None
        qhat = self.threshold(test_weight)
        pset = self.prediction_set(probs, test_weight)
        top_label, top_prob = max(probs.items(), key=lambda kv: kv[1])
        if self.mode == "score":
            emit = pset == ["correct"]
            emitted = "correct" if emit else None
        else:
            emit = len(pset) == 1
            emitted = pset[0] if emit else None
        if self.weighted and math.isinf(qhat):
            emit, emitted = False, None
            reason = "test weight leaves no finite conformal threshold"
        elif emit:
            reason = f"prediction set is a singleton at alpha={self.alpha}"
        elif not pset:
            reason = "prediction set is empty: no label clears the conformal threshold"
        elif self.mode == "score" and pset == ["incorrect"]:
            reason = "prediction set is {incorrect}: the answer is confidently wrong"
        else:
            reason = f"prediction set has {len(pset)} labels: not confident enough to emit one"
        result = {
            "decision": "emit" if emit else "abstain",
            "emitted_label": emitted,
            "prediction_set": pset,
            "top_label": top_label,
            "top_prob": round(top_prob, 6),
            "tau": None if math.isinf(qhat) else round(1.0 - qhat, 6),
            "alpha": self.alpha,
            "reason": reason,
        }
        if self.weighted:
            result["weighted"] = True
        if self.class_conditional:
            result["class_conditional"] = True
            result["per_label_tau"] = self.per_label_tau()
        return result

    def evaluate(self, records):
        """Empirical metrics on labelled records (not the guarantee)."""
        records = list(records)
        if not records:
            raise ValueError("evaluation set is empty")
        covered = emitted = emitted_wrong = set_size_total = 0
        per_label = {}
        for record in records:
            mode, probs, label = normalize_record(record)
            if mode != self.mode:
                raise ValueError(f"gate was calibrated in {self.mode!r} mode, record is {mode!r} mode")
            decision = self.decide_record(record)
            pset = decision["prediction_set"]
            set_size_total += len(pset)
            covered += label in pset
            bucket = per_label.setdefault(
                label, {"n": 0, "covered": 0, "emitted": 0, "emitted_wrong": 0}
            )
            bucket["n"] += 1
            bucket["covered"] += label in pset
            if decision["decision"] == "emit":
                emitted += 1
                emitted_wrong += decision["emitted_label"] != label
                bucket["emitted"] += 1
                bucket["emitted_wrong"] += decision["emitted_label"] != label
        n = len(records)
        return {
            "n": n,
            "alpha": self.alpha,
            "coverage": round(covered / n, 6),
            "emit_rate": round(emitted / n, 6),
            "abstain_rate": round(1.0 - emitted / n, 6),
            "selective_error": round(emitted_wrong / emitted, 6) if emitted else None,
            "marginal_emitted_error": round(emitted_wrong / n, 6),
            "mean_prediction_set_size": round(set_size_total / n, 6),
            # Marginal coverage can hide a systematically under-covered
            # label; this is where that shows up, Mondrian gate or not.
            "per_label": {
                label: {
                    "n": bucket["n"],
                    "coverage": round(bucket["covered"] / bucket["n"], 6),
                    "emit_rate": round(bucket["emitted"] / bucket["n"], 6),
                    "selective_error": (
                        round(bucket["emitted_wrong"] / bucket["emitted"], 6)
                        if bucket["emitted"]
                        else None
                    ),
                }
                for label, bucket in sorted(per_label.items())
            },
        }

    def check_shift(self, records, ks_threshold=0.2, mean_shift_threshold=0.15):
        """Heuristic warning that live scores no longer look like calibration.

        Compares the distribution of top-label probabilities against the
        calibration quantiles (approximate two-sample KS statistic).
        A warning means the conformal guarantee should not be trusted
        until recalibration; no warning is not proof of no shift.
        """
        top_probs = []
        for record in records:
            mode, probs, _ = normalize_record(record, require_label=False)
            if mode != self.mode:
                raise ValueError(f"gate was calibrated in {self.mode!r} mode, record is {mode!r} mode")
            top_probs.append(max(probs.values()))
        if not top_probs:
            raise ValueError("shift-check set is empty")
        live = sorted(top_probs)
        cal = self.calibration_top_prob_quantiles
        ks = 0.0
        for i, value in enumerate(live):
            live_cdf = (i + 1) / len(live)
            cal_cdf = sum(1 for q in cal if q <= value) / len(cal)
            ks = max(ks, abs(live_cdf - cal_cdf))
        live_mean = sum(live) / len(live)
        mean_shift = abs(live_mean - self.calibration_top_prob_mean)
        warning = ks > ks_threshold or mean_shift > mean_shift_threshold
        return {
            "n": len(live),
            "ks_statistic_approx": round(ks, 6),
            "ks_threshold": ks_threshold,
            "calibration_top_prob_mean": round(self.calibration_top_prob_mean, 6),
            "live_top_prob_mean": round(live_mean, 6),
            "mean_shift": round(mean_shift, 6),
            "mean_shift_threshold": mean_shift_threshold,
            "warning": warning,
            "message": (
                "live scores differ from calibration: recalibrate before trusting the guarantee"
                if warning
                else "no shift detected by this heuristic (not proof of exchangeability)"
            ),
        }

    def to_dict(self):
        # Class-conditional gates bump the format to /2 (per-label
        # thresholds are load-bearing, so an older reader must refuse
        # rather than silently apply the pooled tau). Marginal gates
        # stay /1; this reader accepts both.
        result = {
            "format": "conformal-gate/2" if self.class_conditional else "conformal-gate/1",
            "alpha": self.alpha,
            "n_calibration": self.n_calibration,
            "qhat": None if math.isinf(self.qhat) else self.qhat,
            "tau": None if math.isinf(self.qhat) else self.tau,
            "mode": self.mode,
            "labels": self.labels,
            "calibration_top_prob_mean": self.calibration_top_prob_mean,
            "calibration_top_prob_quantiles": self.calibration_top_prob_quantiles,
            "calibration_stats": self.calibration_stats,
            "warnings": self.warnings,
            "class_conditional": bool(self.class_conditional),
            "per_label_qhat": {
                label: None if math.isinf(qhat) else qhat
                for label, qhat in sorted(self.per_label_qhat.items())
            },
            "per_label_n": dict(sorted(self.per_label_n.items())),
        }
        if self.weighted:
            result.update(format="conformal-gate/3", qhat=None, tau=None,
                          weighted_scores=self.weighted_scores,
                          calibration_weights=self.calibration_weights)
        return result

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("gate must be a JSON object")
        if data.get("format") not in ("conformal-gate/1", "conformal-gate/2", "conformal-gate/3"):
            raise ValueError(f"unknown gate format: {data.get('format')!r}")
        _validate_gate_fields(data)
        weighted = data["format"] == "conformal-gate/3"
        scores = data.get("weighted_scores") if weighted else None
        weights = data.get("calibration_weights") if weighted else None
        if weighted:
            if data.get("qhat") is not None or data.get("tau") is not None:
                raise ValueError("weighted gate must not contain a fixed threshold")
            if not isinstance(scores, list) or not isinstance(weights, list):
                raise ValueError("invalid weighted gate format")
            if len(scores) != data["n_calibration"]:
                raise ValueError("weighted gate calibration count mismatch")
            weighted_conformal_quantile(scores, weights, data["alpha"], 1)
        return cls(
            weighted_scores=scores, calibration_weights=weights,
            alpha=data["alpha"],
            n_calibration=data["n_calibration"],
            qhat=math.inf if data["qhat"] is None else data["qhat"],
            mode=data["mode"],
            labels=data["labels"],
            calibration_top_prob_mean=data["calibration_top_prob_mean"],
            calibration_top_prob_quantiles=data["calibration_top_prob_quantiles"],
            calibration_stats=data.get("calibration_stats", {}),
            warnings=data.get("warnings", []),
            class_conditional=data.get("class_conditional", False),
            per_label_qhat={
                label: math.inf if qhat is None else qhat
                for label, qhat in data.get("per_label_qhat", {}).items()
            },
            per_label_n=dict(data.get("per_label_n", {})),
        )

    def save(self, path):
        """Write the gate JSON to ``path``; ``path == "-"`` writes stdout.

        Mirrors ``Gate.load("-")`` so calibration pipes straight into a
        decision: ``conformal-gate calibrate cal.jsonl --out - |
        conformal-gate decide --gate - --score 0.97``.
        """
        if str(path) == "-":
            json.dump(self.to_dict(), sys.stdout, indent=2, sort_keys=True)
            sys.stdout.write("\n")
            return
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, sort_keys=True)
            fh.write("\n")

    @classmethod
    def load(cls, path):
        """Load a gate JSON file; ``path == "-"`` reads stdin instead.

        Mirrors ``load_records("-")`` so a gate can be piped straight
        into a decision: ``cat gate.json | conformal-gate decide
        --gate - --score 0.97``. Invalid JSON fails exactly as a bad
        gate file does.
        """
        if str(path) == "-":
            return cls.from_dict(json.loads(sys.stdin.read()))
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


def calibrate(records, alpha=0.1, class_conditional=False, *, weighted=False):
    """Build a Gate from labelled calibration records.

    With ``class_conditional=True`` (probs mode only) each label gets
    its own Mondrian quantile from the records whose true label it is,
    so coverage holds per label rather than only marginally. Labels
    that never appear as a true label, or appear too rarely for
    ``alpha``, get an infinite threshold: they can never be ruled out
    and every decision involving them abstains.
    """
    records = list(records)
    if not records:
        raise ValueError("calibration set is empty")
    modes, labels, nonconformity, top_probs = set(), set(), [], []
    per_label_scores = {}
    for record in records:
        mode, probs, label = normalize_record(record)
        modes.add(mode)
        labels.update(probs)
        score = 1.0 - probs[label]
        nonconformity.append(score)
        per_label_scores.setdefault(label, []).append(score)
        top_probs.append(max(probs.values()))
    if len(modes) != 1:
        raise ValueError("calibration records mix 'score' and 'probs' modes; pick one")
    mode = modes.pop()
    if class_conditional and mode != "probs":
        raise ValueError(
            "class_conditional calibration needs probs-mode records "
            "({'probs': {...}, 'label': ...}); score mode has no per-label split"
        )
    weights = None
    if weighted:
        if class_conditional:
            raise ValueError("weighted calibration is marginal only")
        if any("weight" not in record for record in records):
            raise ValueError("weighted calibration requires a weight on every record")
        weights = [record["weight"] for record in records]
        weighted_conformal_quantile(nonconformity, weights, alpha, 1)
    qhat = conformal_quantile(nonconformity, alpha)
    warnings = []
    min_n_for_alpha = math.ceil(1.0 / alpha) - 1
    if weighted:
        warnings.append("weighted threshold depends on the test-point likelihood ratio")
    elif math.isinf(qhat):
        warnings.append(
            f"n={len(records)} is too small for alpha={alpha} (need at least "
            f"{min_n_for_alpha} for a finite threshold): gate will always abstain"
        )
    elif len(records) < 100:
        warnings.append(
            f"n={len(records)} calibration records: threshold is valid but coarse; "
            "a few hundred records give a much stabler emit rate"
        )
    per_label_qhat, per_label_n = {}, {}
    if class_conditional:
        for label in sorted(labels):
            scores = per_label_scores.get(label, [])
            per_label_n[label] = len(scores)
            per_label_qhat[label] = (
                conformal_quantile(scores, alpha) if scores else math.inf
            )
            if math.isinf(per_label_qhat[label]):
                warnings.append(
                    f"label {label!r}: n={len(scores)} is too small for alpha={alpha} "
                    f"(need at least {min_n_for_alpha}): it can never be ruled out, "
                    "so decisions involving it always abstain"
                )
            elif len(scores) < 100:
                warnings.append(
                    f"label {label!r}: n={len(scores)} calibration records: its "
                    "per-label threshold is valid but coarse; class-conditional "
                    "calibration needs a few hundred records per label for a "
                    "stable emit rate"
                )
    gate = Gate(
        alpha=alpha,
        n_calibration=len(records),
        qhat=qhat,
        mode=mode,
        labels=sorted(labels),
        calibration_top_prob_mean=sum(top_probs) / len(top_probs),
        calibration_top_prob_quantiles=_quantiles(top_probs),
        warnings=warnings,
        class_conditional=class_conditional,
        per_label_qhat=per_label_qhat,
        per_label_n=per_label_n,
        weighted_scores=nonconformity if weighted else None,
        calibration_weights=weights,
    )
    # In-sample stats, labelled as such wherever they are shown.
    # Calibration may contain zero weights, which are invalid test ratios.
    # Do not report misleading in-sample weighted evaluation.
    if not weighted:
        gate.calibration_stats = gate.evaluate(records)
    return gate


DEFAULT_SWEEP_ALPHAS = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3)


def sweep_alphas(
    calibration_records,
    evaluation_records=None,
    alphas=DEFAULT_SWEEP_ALPHAS,
    class_conditional=False,
    *,
    weighted=False,
):
    """Risk/coverage curve over alpha, for choosing alpha before shipping.

    Calibrates one gate per alpha on ``calibration_records`` and evaluates
    each on ``evaluation_records`` (held-out records are strongly
    preferred; when omitted the calibration records are reused and every
    row is flagged ``in_sample``, which overstates coverage). The
    conformal guarantee is per-alpha and marginal, exactly as stated at
    the top of this module; the empirical columns show what each alpha
    would have cost in abstentions and bought in emitted-error terms on
    the evaluation set. Prediction sets shrink (nested) as alpha grows,
    so empirical coverage is non-increasing along the sweep.

    With ``weighted=True`` each gate is a weighted (covariate-shift)
    gate: calibration and evaluation records must both carry ``weight``
    (the target/source likelihood ratio), and held-out evaluation
    records are required — in-sample weighted rows would not be
    coverage evidence, mirroring ``calibrate``. There is no single
    tau for a weighted gate (the threshold depends on each test
    point's weight), so weighted rows report ``tau`` and
    ``always_abstains`` as ``None`` with ``weighted: True``.
    """
    calibration_records = list(calibration_records)
    if weighted and class_conditional:
        raise ValueError("weighted calibration is marginal only")
    in_sample = evaluation_records is None
    if weighted and in_sample:
        raise ValueError(
            "weighted sweep requires held-out evaluation records "
            "(in-sample weighted rows are not coverage evidence)"
        )
    evaluation_records = calibration_records if in_sample else list(evaluation_records)
    if not evaluation_records:
        raise ValueError("evaluation set is empty")
    if weighted and any("weight" not in record for record in evaluation_records):
        raise ValueError("weighted sweep requires a weight on every evaluation record")
    alphas = sorted({float(a) for a in alphas})
    if not alphas:
        raise ValueError("alphas must be non-empty")
    rows = []
    for alpha in alphas:
        gate = calibrate(
            calibration_records,
            alpha=alpha,
            class_conditional=class_conditional,
            weighted=weighted,
        )
        stats = gate.evaluate(evaluation_records)
        rows.append(
            {
                "alpha": alpha,
                "tau": None if weighted or math.isinf(gate.qhat) else round(gate.tau, 6),
                "always_abstains": None if weighted else math.isinf(gate.qhat),
                "weighted": weighted,
                "coverage": stats["coverage"],
                "emit_rate": stats["emit_rate"],
                "abstain_rate": stats["abstain_rate"],
                "selective_error": stats["selective_error"],
                "marginal_emitted_error": stats["marginal_emitted_error"],
                "mean_prediction_set_size": stats["mean_prediction_set_size"],
                "in_sample": in_sample,
                "class_conditional": class_conditional,
                "per_label_coverage": {
                    label: bucket["coverage"] for label, bucket in stats["per_label"].items()
                },
            }
        )
    return rows


_CSV_TRUE = {"true", "1"}
_CSV_FALSE = {"false", "0"}


def _csv_number(value, what, line):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"line {line}: {what} must be a number, got {value!r}") from None
    if math.isnan(number) or math.isinf(number):
        raise ValueError(f"line {line}: {what} must be finite, got {value!r}")
    return number


def _load_csv_records(fh):
    reader = csv.DictReader(fh)
    if reader.fieldnames is None:
        return []
    headers = [(name or "").strip() for name in reader.fieldnames]
    if not any(headers):
        raise ValueError("line 1: CSV header row is empty")
    if len(set(headers)) != len(headers):
        raise ValueError(f"line 1: duplicate CSV columns in {headers}")
    prob_columns = [(h, h[2:].strip()) for h in headers if h.startswith("p_")]
    if "score" in headers and prob_columns:
        raise ValueError("line 1: CSV mixes 'score' mode with 'p_<label>' columns; pick one")
    if "score" not in headers and not prob_columns:
        raise ValueError(
            "line 1: CSV needs either 'score' (+ 'correct') columns or "
            "'label' + one 'p_<label>' column per label"
        )
    if prob_columns and any(not label for _, label in prob_columns):
        raise ValueError("line 1: 'p_' column with an empty label")
    if len({label for _, label in prob_columns}) != len(prob_columns):
        raise ValueError("line 1: duplicate 'p_<label>' labels after trimming whitespace")
    # DictReader keys rows by the raw header names; re-key by trimmed ones.
    raw_to_trimmed = dict(zip(reader.fieldnames, headers))
    records = []
    for raw_row in reader:
        line = reader.line_num
        if raw_row.get(None):
            raise ValueError(f"line {line}: row has more fields than the header")
        row = {raw_to_trimmed[k]: (v.strip() if isinstance(v, str) else v) for k, v in raw_row.items()}
        if any(v is None for v in row.values()):
            raise ValueError(f"line {line}: row has fewer fields than the header")
        if "score" in headers:
            score = _csv_number(row.get("score"), "score", line)
            if not 0.0 <= score <= 1.0:
                raise ValueError(f"line {line}: score must be in [0, 1], got {row.get('score')!r}")
            record = {"score": score}
            correct = (row.get("correct") or "").lower()
            if correct in _CSV_TRUE:
                record["correct"] = True
            elif correct in _CSV_FALSE:
                record["correct"] = False
            elif correct:
                raise ValueError(
                    f"line {line}: 'correct' must be true/false/1/0, got {row.get('correct')!r}"
                )
            # Empty/absent 'correct' = unlabelled record (decide/check-shift).
        else:
            probs = {}
            for column, label in prob_columns:
                value = _csv_number(row.get(column), column, line)
                if value < 0:
                    raise ValueError(f"line {line}: {column} must be non-negative, got {row.get(column)!r}")
                probs[label] = value
            if sum(probs.values()) <= 0:
                raise ValueError(f"line {line}: 'p_<label>' values must not sum to zero")
            record = {"probs": probs}
            label = row.get("label") or ""
            if label:
                if label not in probs:
                    raise ValueError(f"line {line}: label {label!r} has no 'p_{label}' column")
                record["label"] = label
        if row.get("weight"):
            record["weight"] = _csv_number(row["weight"], "weight", line)
        records.append(record)
    return records


def _looks_like_csv(text):
    first = text.lstrip("\ufeff").splitlines()[0].strip() if text.strip() else ""
    if not first or first[0] in "{[":
        return False
    fields = [f.strip().lower() for f in first.split(",")]
    return any(f in {"score", "label"} or f.startswith("p_") for f in fields)


def _parse_records_text(text):
    text = text.strip()
    if not text:
        return []
    if _looks_like_csv(text):
        return _load_csv_records(io.StringIO(text))
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError("JSON input must be an array of record objects")
        return data
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_records(path):
    """Load records from JSONL, a JSON array, or CSV (``.csv`` suffix).

    ``path == "-"`` reads stdin instead, sniffing JSONL / JSON array /
    CSV from the content, so records can be piped from a judge export:
    ``judge-export | conformal-gate decide --gate gate.json --input -``.

    CSV needs a header row. Score mode: ``score,correct`` columns
    (``correct`` accepts true/false/1/0, case-insensitive; empty means
    unlabelled). Probs mode: a ``label`` column plus one ``p_<label>``
    column per label (empty label means unlabelled). Extra columns
    (ids, timestamps) are ignored. Malformed rows raise with the line
    number; they are never silently skipped.
    """
    if str(path) == "-":
        return _parse_records_text(sys.stdin.read())
    if os.path.splitext(str(path))[1].lower() == ".csv":
        with open(path, encoding="utf-8-sig", newline="") as fh:
            return _load_csv_records(fh)
    with open(path, encoding="utf-8") as fh:
        return _parse_records_text(fh.read())
