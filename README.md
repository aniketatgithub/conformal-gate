# conformal-gate

[![CI](https://github.com/aniketatgithub/conformal-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/aniketatgithub/conformal-gate/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE) [![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**The guarantee, first, because it is narrower than it sounds:** if your
calibration records and future records are exchangeable (same
distribution, no shift), then marginally `P(true label in prediction
set) >= 1 - alpha`, so `P(emit a wrong answer) <= alpha` over *all*
inputs. It is not a bound on the error rate among emitted answers only,
and distribution shift voids this unweighted guarantee. This tool ships a shift-warning check
for exactly that reason, instead of hiding it in fine print.

An emit/abstain gate for LLM answers and LLM-as-judge verdicts, built on
split conformal prediction. You bring a labelled calibration set
(confidence score + was it actually correct); the gate derives the
threshold from the data at your chosen `alpha`, instead of you picking
"0.8 feels safe". Below the bar, it abstains — route those to a human,
a bigger model, or a retry.

## Optional weighted calibration under covariate shift

Weighted calibration is marginal only and requires known target/source
covariate density ratios, target support covered by source, and unchanged
conditional label distribution (Y given X). Under these assumptions,
weighted split conformal gives marginal target-distribution coverage of
at least 1 - alpha, not a bound conditional on emission. Estimated
weights do not automatically inherit that finite-sample guarantee.
Arbitrary drift is not corrected by weighting.

Opt in with `calibrate --weighted`. Supply a finite nonnegative
`weight` in every calibration record (JSON/JSONL or CSV), with positive
total mass. Supply a finite strictly positive test weight on the same
scale in each decision or evaluation record, or via `decide --weight`
for a single record. The test weight contributes mass at infinity;
the gate abstains if no finite threshold reaches the target. The
weighted gate uses format `conformal-gate/3`; existing /1 and /2 gates
remain readable. No fixed tau or in-sample weighted metrics are reported.

```bash
conformal-gate calibrate weighted.jsonl --weighted --alpha 0.1 --out gate.json
conformal-gate decide --gate gate.json --score 0.9 --weight 2
conformal-gate sweep --calibration weighted.jsonl --input heldout.jsonl --weighted
```

`sweep --weighted` draws the same risk/coverage curve for weighted
gates, under the same likelihood-ratio assumptions above. Calibration
and held-out records must both carry `weight`, and `--input` is
required: in-sample weighted rows are not coverage evidence, so they
are refused rather than flagged. Weighted rows report `tau: null`
with `weighted: true` — the threshold depends on each test point's
weight, so there is no single tau to print. `--weighted` cannot be
combined with `--class-conditional` (weighted Mondrian is not
implemented).

## Demo (simulated judge, labelled)

```bash
git clone https://github.com/aniketatgithub/conformal-gate
cd conformal-gate
python -m conformal_gate.demo
```

```text
conformal-gate demo [simulated judge scores, no real model]
calibration n=400  alpha=0.1  qhat=0.746  tau=0.254
rule: emit only if the prediction set is exactly {correct}; abstain otherwise
  score=0.97 -> emit    set=['correct']
  score=0.72 -> abstain set=['correct', 'incorrect']
  score=0.41 -> abstain set=['incorrect', 'correct']
held-out simulated n=400: coverage=0.910 (target >= 0.90), emit_rate=0.720, selective_error=0.125, marginal_emitted_error=0.090 (bound: alpha=0.1)
shift check on a degraded simulated judge: warning=True (KS~0.209, mean 0.805 -> 0.750) -- recalibrate before trusting the gate
```

Note `selective_error=0.125 > alpha=0.1` while
`marginal_emitted_error=0.090 <= alpha`: that gap is the whole point of
the first paragraph. Anyone selling you an abstention threshold without
saying which error rate is bounded is selling you the wrong number.

For scripts, `python -m conformal_gate demo --json` returns one JSON object
with `simulated: true`, `alpha`, held-out `n`, `coverage`, `emit_rate`,
`selective_error`, and `marginal_emitted_error`. Without `--json`, the
CLI retains the human-readable demo above.

To vary the demo without changing any files:

```bash
python -m conformal_gate demo --alpha 0.05 --seed 3 --n 1000 --json
```

The defaults are `--alpha 0.1`, `--seed 7`, and `--n 400`. The demo
generates `n` records for each of calibration and held-out evaluation;
the latter uses the calibration seed plus one. Use an alpha strictly
between 0 and 1 and at least one record per split.

## Use it on your own scores

Calibration records are JSONL or CSV (`.csv` suffix), in either of
two modes:

```jsonl
{"score": 0.93, "correct": true}
{"score": 0.61, "correct": false}
```

```jsonl
{"probs": {"A": 0.7, "B": 0.3}, "label": "A"}
```

```csv
score,correct
0.93,true
0.61,false
```

CSV needs a header row: `score,correct` for score mode (`correct`
accepts true/false/1/0, case-insensitive; empty = unlabelled, for
`decide`/`check-shift` inputs), or a `label` column plus one
`p_<label>` column per label for probs mode. Extra columns (ids,
timestamps) are ignored; malformed rows fail with the line number
instead of being silently skipped. Every CLI command that takes
records accepts either format.

Score mode is for a judge/verifier that outputs P(answer is correct);
probs mode is for a classifier or pairwise judge with per-label
probabilities. In probs mode, labels must be unique after conversion
to strings. Values must be finite and non-negative, with a positive
sum. The gate normalises scores that do not sum to one. If the sum
overflows, it first divides each score by the largest score.

```bash
pip install .   # not on PyPI yet; install from source
conformal-gate demo --json  # simulated metrics as one JSON object
conformal-gate calibrate calibration.jsonl --alpha 0.1 --out gate.json
conformal-gate decide --gate gate.json --score 0.97      # exit 0 = emit
conformal-gate decide --gate gate.json --score 0.62      # exit 2 = abstain
conformal-gate decide --gate gate.json --input live.jsonl  # batch: one JSON
# decision per line on stdout (pure JSONL for pipes), a one-line
# "decide: N records, E emit, A abstain" summary on stderr; exit 0 if all
# emit, 2 if any abstains, 1 on input error (nothing partial on stdout,
# no summary)
judge-export | conformal-gate decide --gate gate.json --input -  # stdin,
# JSONL/JSON/CSV sniffed; "-" works for every records input
cat gate.json | conformal-gate decide --gate - --score 0.97  # gate via
# stdin too (decide/evaluate/check-shift/inspect); --gate - with --input - is a
# usage error (exit 1) since both cannot read stdin
conformal-gate calibrate calibration.jsonl --out - | \
  conformal-gate decide --gate - --score 0.97  # --out - writes the gate
# JSON to stdout (stats payload moves to stderr, stdout stays one JSON)
conformal-gate evaluate --gate gate.json --input heldout.jsonl \
    --min-coverage 0.88 --min-per-label-coverage 0.8 \
    --max-selective-error 0.15 --min-emit-rate 0.5
# CI gate, exit 2 on failures, including undefined selective error;
# --min-emit-rate catches a gate that passes by abstaining on nearly everything.
# Every evaluate threshold must be in [0, 1]: nan/inf or out-of-range is a
# usage error (exit 1, nothing on stdout), never a silent pass
conformal-gate check-shift --gate gate.json --input live.jsonl  # exit 2 on drift warning
# Tune the warning with --ks-threshold / --mean-shift-threshold
# (defaults 0.2 / 0.15); each must be in [0, 1] — nan/inf or
# out-of-range is a usage error (exit 1, nothing on stdout)
conformal-gate sweep --calibration calibration.jsonl --input heldout.jsonl
# sweep takes "-" for either input, but --calibration - with --input -
# is a usage error (exit 1) since both cannot read stdin
conformal-gate inspect --gate gate.json   # mode/alpha/tau/n/warnings
# summary without deciding (--json for one JSON object; per-label tau
# and n on Mondrian gates; tau is null with a note on weighted gates,
# whose threshold depends on the test-point weight)
```

Or as a library:

```python
from conformal_gate import calibrate

gate = calibrate([{"score": 0.93, "correct": True}, ...], alpha=0.1)
gate.decide_record({"score": 0.97})   # {'decision': 'emit', ...}
gate.evaluate(held_out_records)       # coverage, emit_rate, selective_error, ...
gate.check_shift(live_records)        # heuristic drift warning
gate.save("gate.json")
```

Choosing `alpha` is choosing how many answers you route away to bound
the marginal emitted-error rate. `sweep` prints that trade-off as a
risk/coverage curve over alpha (held-out records via `--input`; without
it the rows are in-sample and flagged as such). On the simulated
example pair in `examples/`:

```text
$ conformal-gate sweep --calibration examples/judge-calibration.jsonl --input examples/judge-heldout.jsonl
alpha  tau     coverage  emit   selective_err  marginal_err
0.01   0.069   0.990     0.115  0.087         0.010
0.05   0.144   0.980     0.380  0.053         0.020
0.1    0.239   0.940     0.655  0.092         0.060
0.2    0.370   0.855     0.920  0.158         0.145
```

Read it as: at alpha=0.1 this (simulated) judge emits 65.5% of answers
with 6.0% marginal emitted error on held-out data; tightening to 0.05
emits only 38%. The guarantee is per-alpha and marginal, as stated at
the top; `sweep_alphas(...)` is also importable as a library call.

`examples/` contains a small simulated calibration/held-out pair so the
commands above run before you have data of your own. It is simulated;
replace it with your labelled records — a few hundred is a good start,
and the gate warns when `n` is too small for your `alpha` (below that,
it always abstains rather than pretending).

### Per-label (Mondrian) calibration

Marginal coverage can hide a label that is systematically
under-covered: a rare, hard label can sit at 0% coverage while the
majority label carries the average past `1 - alpha`. `evaluate`
reports `per_label` coverage so you can see that, and
`--min-per-label-coverage` turns it into a CI gate (exit 2 naming
every under-covered label with its n). Probs mode can also
fix it with opt-in class-conditional (Mondrian) calibration — a
separate threshold per true label, so coverage holds per label:

```bash
conformal-gate calibrate calibration.jsonl --alpha 0.1 \
    --class-conditional --out gate.json
```

```python
gate = calibrate(records, alpha=0.1, class_conditional=True)
```

The trade-off is real: each label's threshold is only as stable as
that label's own calibration count, so you now want a few hundred
records *per label*, not in total. A label with too few records for
your `alpha` (or one that never appears as a true label) gets an
infinite threshold — it can never be ruled out, so decisions
involving it always abstain, and calibration warns by name.
Class-conditional gates save as format `conformal-gate/2`; older
`conformal-gate/1` gates still load. On load, `format` and
`class_conditional` must agree: `/2` requires `true`, while `/1` and
`/3` require `false` or no field at all. A mismatch or a non-boolean
value is rejected like any other bad gate. The stored
`calibration_top_prob_mean` must also lie within the range of
`calibration_top_prob_quantiles`, as any real mean of those top-probs
does, and `calibration_top_prob_quantiles[0]` must be at least
`1 / len(labels)` (the smallest normalised top-label probability any
record can produce); a hand-edited value outside those bounds would
corrupt the shift check's baseline and is rejected on load. Score-mode gates must list
`labels` as exactly `["correct", "incorrect"]`, the only label set
score calibration writes; any other list is rejected on load rather
than letting decide emit a label the gate does not list. A finite
`qhat` (or per-label threshold) also requires enough calibration
records to support `alpha` — at least `ceil(1/alpha) - 1` — since
calibration writes an infinite, always-abstain threshold below
that size; a finite threshold under it is rejected on load. The
converse is checked too: at or above that size calibration always
writes a finite threshold, so a null `qhat` (or null per-label
threshold whose label has enough records) is rejected on load
instead of silently abstaining on everything. Weighted (`/3`)
gates are exempt — they carry no fixed threshold by design. On a
class-conditional gate the `per_label_n` counts must also sum to
`n_calibration`, as they do when calibration counts each record
once under its true label; a mismatch is rejected on load. Pooled
(`/1`) and weighted (`/3`) gates must not carry non-empty
`per_label_qhat` or `per_label_n` dicts; carrying them on a
non-class-conditional gate is rejected on load. A non-null `tau`
must also match `1 - qhat` (within 6-decimal rounding), and `tau`
must be `null` (or absent) when `qhat` is `null`; a mismatched `tau`
is rejected on load instead of being silently ignored. Unknown
top-level fields are rejected on load too, naming the offending
key(s): `calibrate` never writes them, so an extra key means a
hand-edited or corrupted gate. `warnings` entries must be non-empty,
unpadded strings with no duplicates, like `labels`. The weighted-only fields
(`weighted_scores`, `calibration_weights`) are known only on `/3`;
a `/1` or `/2` gate carrying them is rejected as unknown-for-format.
The in-sample `calibration_stats` block is validated the same way:
known keys only, rates in `[0, 1]`, `alpha`/`n` matching the gate,
`per_label` bucket counts summing to the stats `n` (a missing
label bucket is legitimate; only the sum is invariant), `per_label`
n-weighted `emit_rate` and `coverage` matching the top-level
values (within 6-decimal rounding slack), `per_label`
emitted-weighted `selective_error` (weights `n * emit_rate`)
matching the top-level `selective_error`, and
`selective_error` null exactly when `emit_rate` is 0, at the top
level and in every `per_label` bucket. `coverage` must also fit what
the emit numbers allow: every emitted-correct record is covered and
no emitted-wrong one is, so
`emit_rate * (1 - selective_error) <= coverage <= emit_rate * (1 - selective_error) + abstain_rate`
(lower bound 0 when nothing emitted), within 6-decimal rounding
slack, at the top level and per bucket (bucket abstain is
`1 - emit_rate`); it is checked only when all three fields are present.
When both `mean_prediction_set_size` and `emit_rate` are present,
`mean_prediction_set_size` must also fit
`emit_rate <= mean_prediction_set_size <= emit_rate + (1 - emit_rate) * len(labels)`
within 6-decimal rounding slack, because emitted records always have set
size 1 and abstained records have set size 0 or at least 2 (at most
`len(labels)`). When `n` is present (and below `1_000_000`), `coverage`,
`emit_rate`, `abstain_rate`, and `marginal_emitted_error` must each match
an integer count in `[0, n]` rounded to 6 decimals, and
`mean_prediction_set_size` must match an integer total in
`[0, n * len(labels)]`. The same integer-count check runs for each
`per_label` bucket that includes `n` (below `1_000_000`): `coverage` and
`emit_rate` against `[0, n]`, and non-null `selective_error` against the
bucket's emitted count when `emit_rate` is also present.

## How it works

Least-ambiguous-classifier (LAC) split conformal prediction
(Sadinle, Lei & Wasserman, 2019): nonconformity is `1 - p(true label)`,
the threshold `qhat` is the finite-sample-corrected `1 - alpha`
quantile of calibration nonconformity, and the prediction set is every
label with `p(label) >= 1 - qhat`. Emit only on a singleton set (score
mode: only `{correct}`); abstain on empty, ambiguous, or
confidently-wrong sets, each with a stated reason.

What this is not:

- Not conformal risk control / FDR control over emitted answers
  (Angelopoulos et al.; SCOPE for pairwise judging). If you need the
  *selective* error rate bounded, that is the right tool and this
  README will not pretend otherwise. `evaluate` reports selective error
  empirically so you can see it.
- Not a calibration method: garbage scores in, honest abstentions out.
  If your judge's 0.9 means 50% correct, the gate will abstain a lot.
  That is it working.
- Not shift-proof: `check-shift` compares live top-probability
  distribution to calibration (approximate KS + mean shift, heuristic
  thresholds). No warning is not proof of exchangeability.

Related work this builds on, credited: conformal abstention for LLM
hallucination (Abbasi-Yadkori et al.,
[arXiv:2405.01563](https://arxiv.org/abs/2405.01563)), LAC prediction
sets (Sadinle et al., 2019), and the conformal-risk-control line
(Angelopoulos et al.). Independent implementation; not affiliated with
any of those authors.

## Tests

```bash
python -m unittest discover -s tests
```

156 deterministic tests, stdlib only: quantile rank math (including the
too-small-calibration infinite threshold), emit/abstain in both modes
with paired safe controls, hand-checked evaluation metrics, held-out
coverage tracking alpha on seeded simulated data, shift warning firing
and not firing, gate JSON round-trip (including pre-Mondrian
`conformal-gate/1` gates), Mondrian per-label calibration fixing a
deliberately under-covered label, alpha-sweep monotonicity,
in-sample flagging and weighted-sweep equivalence/shift/rejections,
CSV loading in both modes with line-numbered
malformed-row errors, batch decide + stdin piping, CLI exit codes,
demo smoke test.
CI runs Python 3.10-3.13 plus the demo.

## Related

- [shardeval](https://github.com/aniketatgithub/shardeval) — does your
  eval survive being sharded across turns?
- [camelguard](https://github.com/aniketatgithub/camelguard) —
  plan-then-execute runtime so untrusted data cannot change tool calls.
- [compactionguard](https://github.com/aniketatgithub/compactionguard)
  — never lose a constraint to context compaction.
- [oncall-skills](https://github.com/aniketatgithub/oncall-skills) —
  deterministic change-safety checks for production changes.

MIT licensed.
