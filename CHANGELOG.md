# Changelog

All notable changes to conformal-gate. Format follows Keep a Changelog;
versions follow semver over the public API in `conformal_gate/__init__.py`.

## [Unreleased]

### Fixed
- `conformal_quantile` now rejects non-numeric (including `bool`), `NaN`,
  infinite, and out-of-`[0, 1]` nonconformity scores with a `ValueError`
  naming the offending value, matching `weighted_conformal_quantile`.
  Ordinary score lists, too-small `inf` thresholds, and empty-list errors
  are unchanged. Closes #86. 1 more test (156 total).

## [0.22.35] - 2026-12-31

### Fixed
- `normalize_record` and `calibrate` now reject non-finite `probs` values
  and keys that map to the same label after string conversion. If the
  sum of finite scores overflows, `normalize_record` rescales them so
  two scores of `1e308` yield `0.5` each and the calibrated gate can
  be reloaded. Closes #84. 6 more tests (155 total).

## [0.22.34] - 2026-12-30

### Fixed
- `normalize_record` (and therefore `calibrate`) now rejects probs-mode
  label keys and true-label values that are empty, whitespace-only, or
  whitespace-padded, raising `ValueError` naming the offending label
  before a gate file can be written that `Gate.from_dict` would reject.
  Ordinary probs labels, score mode, and CSV `p_<label>` whitespace
  trimming are unchanged. Closes #82.

## [0.22.33] - 2026-12-29

### Fixed
- Gate loading now rejects `warnings` entries that are empty,
  whitespace-only or whitespace-padded, and duplicate entries, mirroring
  the `labels` checks: errors name `warnings` and the offending entry,
  and the CLI exits 1 with empty stdout. Calibrate-written gates
  (including ones with real warnings), an empty `warnings` list and a
  missing `warnings` field still load; non-string entries keep their
  existing error. Closes #80.

## [0.22.32] - 2026-12-27

### Fixed
- Gate loading now applies the integer-count check from #76 to
  `per_label` buckets that carry `n` (below `1_000_000`): `coverage`
  and `emit_rate` must match an integer count in `[0, n]` rounded to 6
  decimals, and non-null `selective_error` (when `emit_rate` is present
  and resolves to a unique emitted count) must match an integer count in
  `[0, emitted]`. Errors name `calibration_stats`, `per_label`, the
  label, and the field; the CLI exits 1 with empty stdout.
  Calibrate-written gates, buckets without `n`, null `selective_error`,
  and large bucket `n` still load. Closes #78.

## [0.22.31] - 2026-12-26

### Fixed
- Gate loading now rejects `calibration_stats` where `n` is present (and
  below `1_000_000`) and `coverage`, `emit_rate`, `abstain_rate`, or
  `marginal_emitted_error` does not match any integer count in `[0, n]`
  rounded to 6 decimals, or `mean_prediction_set_size` does not match
  any integer total in `[0, n * len(labels)]`, naming
  `calibration_stats` and the field. The CLI exits 1 with nothing on
  stdout. Calibrate-written gates, stats without `n` or the field, and
  large `n` (`>= 1_000_000`) still load. Closes #76.

## [0.22.30] - 2026-12-25

### Fixed
- Gate loading now rejects `calibration_stats` where both
  `mean_prediction_set_size` and `emit_rate` are present and
  `mean_prediction_set_size` lies outside
  `emit_rate <= mean_prediction_set_size <= emit_rate + (1 - emit_rate) * len(labels)`
  beyond 6-decimal rounding slack, naming `calibration_stats` and
  `mean_prediction_set_size`. The CLI exits 1 with nothing on stdout.
  Calibrate-written gates, means at either bound (including `emit_rate`
  1 with mean 1 and `emit_rate` 0 with mean 0), and stats missing either
  field still load. Closes #74.

## [0.22.29] - 2026-12-24

### Fixed
- Gate loading now rejects `calibration_stats` whose `coverage` lies
  outside what `emit_rate` and `selective_error` allow:
  `emit_rate * (1 - selective_error) <= coverage <= emit_rate *
  (1 - selective_error) + abstain_rate` (lower bound 0 when nothing
  emitted; `abstain_rate` defaults to `1 - emit_rate`), beyond
  6-decimal rounding slack, naming `calibration_stats` and `coverage`;
  the same check runs per `per_label` bucket (abstain `1 - emit_rate`),
  naming `per_label` and the label. The CLI exits 1 with nothing on
  stdout. Calibrate-written gates, including buckets that emit nothing,
  coverage exactly at either bound, and stats or buckets missing any of
  `coverage`, `emit_rate` or `selective_error` still load. Closes #71.

## [0.22.28] - 2026-12-22

### Fixed
- Gate loading now rejects `calibration_stats` where every
  `per_label` bucket carries `n`, `emit_rate` and `selective_error`
  (null when the bucket emitted nothing), the top level emitted
  something, and the emitted-weighted average of bucket
  `selective_error` values (weights `n * emit_rate`) differs from the
  top-level `selective_error` beyond 6-decimal rounding, naming
  `calibration_stats`, `per_label`, and `selective_error`; the CLI
  exits 1 with nothing on stdout. Emitted and wrong counts are rebuilt
  from the 6-decimal rates, so low-emit buckets don't need a loose
  tolerance; a bucket too large for the rebuild to be exact is not
  checked. Calibrate-written gates in formats /1, /2, /3 round-trip,
  including buckets that emit nothing, and buckets missing `n`,
  `emit_rate` or `selective_error`, stats with no top-level
  `selective_error` or nothing emitted, and absent/empty stats still
  load. Closes #69.

## [0.22.27] - 2026-12-20

### Fixed
- Gate loading now rejects `calibration_stats` where every
  `per_label` bucket carries `n` and `coverage`, bucket counts sum
  to stats `n`, a top-level `coverage` is present, and the
  n-weighted average of bucket `coverage` values differs from the
  top-level `coverage` beyond 6-decimal rounding slack, naming
  `calibration_stats`, `per_label`, and `coverage`; the CLI exits 1
  with nothing on stdout. Calibrate-written gates in formats /1, /2,
  /3 round-trip, and buckets missing `n` or `coverage`, stats
  missing `n` or top-level `coverage`, and absent/empty stats still
  load. Closes #68.

## [0.22.26] - 2026-12-18

### Fixed
- Gate loading now rejects `calibration_stats` where every
  `per_label` bucket carries `n` and `emit_rate`, bucket counts sum
  to stats `n`, a top-level `emit_rate` is present, and the
  n-weighted average of bucket `emit_rate` values differs from the
  top-level `emit_rate` beyond 6-decimal rounding slack, naming
  `calibration_stats`, `per_label`, and `emit_rate`; the CLI exits 1
  with nothing on stdout. Calibrate-written gates in formats /1, /2,
  /3 round-trip, and buckets missing `n` or `emit_rate`, stats
  missing `n` or top-level `emit_rate`, and absent/empty stats still
  load. Closes #66.

## [0.22.25] - 2026-12-17

### Fixed
- Gate loading now rejects a `calibration_stats.per_label` bucket
  whose `selective_error` is null with a present non-zero
  `emit_rate`, or non-null with `emit_rate: 0` — the per-bucket
  form of the top-level invariant from 0.22.24 — naming
  `calibration_stats`, the label, and the fields; the CLI exits 1
  with nothing on stdout. Calibrate-written gates in formats /1,
  /2, /3 round-trip (including buckets that abstain on everything:
  null selective, emit 0), buckets missing either field, and
  absent/empty stats still load. Closes #65.

## [0.22.24] - 2026-12-17

### Fixed
- Gate loading now rejects `calibration_stats` breaking the
  selective/marginal error invariant `evaluate()` always writes:
  `marginal_emitted_error` differing from `selective_error *
  emit_rate` beyond 6-decimal rounding slack, `selective_error:
  null` with a non-zero `emit_rate`, or a non-null
  `selective_error` with `emit_rate: 0`, naming
  `calibration_stats` and the fields; the CLI exits 1 with nothing
  on stdout. Consistent stats (including abstain-on-everything,
  where selective is null and emit is 0), stats missing any of the
  three fields, and absent/empty stats still load. Closes #64.

## [0.22.23] - 2026-12-17

### Fixed
- Gate loading now rejects `calibration_stats` whose `emit_rate` and
  `abstain_rate` are both present and do not sum to 1 (allowing the
  6-decimal rounding slack `evaluate()` can produce), naming
  `calibration_stats` and both fields; the CLI exits 1 with nothing
  on stdout. Stats with only one of the two rates, and absent/empty
  stats, still load. Closes #63.

## [0.22.22] - 2026-12-17

### Fixed
- Gate loading now rejects `calibration_stats` whose `per_label`
  bucket counts do not sum to the stats `n` (when both are present),
  naming `calibration_stats` and `per_label`; the CLI exits 1 with
  nothing on stdout. A missing label bucket stays legitimate (score
  mode may carry only `correct`), and stats without `per_label` or
  without `n` still load. Closes #62.

## [0.22.21] - 2026-12-17

### Fixed
- Gate loading now rejects `calibration_stats` whose `alpha` differs
  from the gate `alpha` (beyond a `1e-9` float tolerance) or whose `n`
  differs from `n_calibration`, naming `calibration_stats` and the
  field; the CLI exits 1 with nothing on stdout. Calibrate-written
  gates in formats /1, /2, /3 round-trip unchanged, and absent/empty
  stats still load. Closes #61.

## [0.22.20] - 2026-12-17

### Fixed
- Gate loading now validates `calibration_stats` contents: known
  keys only, rates/coverage finite and in [0, 1], counts positive
  integers, `per_label` entries keyed by gate labels with the same
  checks. Rejections name `calibration_stats` and the bad key; the
  CLI exits 1 with nothing on stdout. Calibrate-written gates in
  formats /1, /2, /3 round-trip unchanged, and absent/empty stats
  still load. Closes #60.

## [0.22.19] - 2026-12-17

### Fixed
- Gate loading now rejects gates whose `calibration_top_prob_quantiles[0]`
  sits below `1 / len(labels)` (beyond a `1e-9` float tolerance) across all
  formats (`conformal-gate/1`, `/2`, `/3`), since top-label probabilities
  cannot fall below `0.5` in score mode or `1/k` with `k` labels in probs
  mode. The `ValueError` names `calibration_top_prob_quantiles`, and the
  CLI exits 1 with nothing on stdout. Closes #58.

## [0.22.18] - 2026-12-17

### Fixed
- Gate loading now rejects a null `qhat` on `conformal-gate/1` and
  `/2` gates when `n_calibration` is at or above
  `ceil(1/alpha) - 1`, the size at which calibration always writes
  a finite threshold; a null (infinite, always-abstain) threshold
  there is a hand-edit or corruption that previously loaded and
  abstained on every record. The Mondrian mirror is checked too: a
  null `per_label_qhat` entry is rejected when that label's
  `per_label_n` is at or above the same minimum. The `ValueError`
  names `qhat` (or `per_label_qhat` and the label), and the CLI
  exits 1 with nothing on stdout, like any other bad gate.
  Controls load unchanged: a genuinely too-small calibration
  (including a label with too few records on `/2`) still loads
  with null thresholds and always abstains, the boundary size with
  a finite `qhat` loads, weighted (`/3`) gates keep `qhat: null` /
  `tau: null` at any size, and valid gates of each format
  round-trip. Closes #57. 2 more tests (138 total).

## [0.22.17] - 2026-12-17

### Fixed
- Gate loading now rejects unknown top-level fields for all three
  formats (`conformal-gate/1`, `/2`, `/3`) instead of silently
  ignoring them. The `ValueError` names the unknown key(s), and the
  CLI exits 1 with nothing on stdout. The weighted-only fields
  (`weighted_scores`, `calibration_weights`) are known only on
  `/3`, so a `/1` or `/2` gate carrying them is rejected as
  unknown-for-format. Valid gates of each format round-trip
  unchanged, including per-label fields on `/2` and weighted-only
  fields on `/3`. Closes #56. 2 more tests (136 total).

## [0.22.16] - 2026-12-17

### Fixed
- Gate loading now rejects a non-null `tau` that disagrees with
  `1 - qhat` (beyond the 6-decimal rounding tolerance `calibrate`
  writes), as well as a non-null `tau` when `qhat` is `null`
  (infinite / always-abstain) or a non-finite/non-numeric `tau`.
  The `ValueError` names `tau`, and the CLI exits 1 with nothing on
  stdout. Controls (`tau` absent, `tau` matching within rounding,
  and `tau: null` with `qhat: null`) load unchanged. Closes #54.
  2 more tests (134 total).

## [0.22.15] - 2026-12-17

### Fixed
- Gate loading now rejects non-class-conditional (`conformal-gate/1`
  pooled and `conformal-gate/3` weighted) gates that carry non-empty
  `per_label_qhat` or `per_label_n` dicts. `calibrate` only writes
  per-label fields for class-conditional (`/2`) gates, and pooled
  gates never apply per-label thresholds in `prediction_set`, so
  carrying them could make a gate look class-conditional while
  deciding pooled. The `ValueError` names the offending field, and
  the CLI exits 1 with nothing on stdout; pooled/weighted gates
  with empty or absent per-label fields and valid `/2` gates load
  unchanged. Closes #52. 2 more tests (132 total).

## [0.22.14] - 2026-12-17

### Fixed
- Class-conditional (`conformal-gate/2`) gates must now have
  `per_label_n` values summing to `n_calibration` on load.
  `calibrate` counts each calibration record once under its true
  label, so any other total is a hand-edit, and inflated counts
  could make an under-supported per-label threshold look backed.
  The `ValueError` names `per_label_n` and `n_calibration`, and the
  CLI exits 1 with nothing on stdout, like any other bad gate;
  valid /2 gates as written by `calibrate`, and /1 and weighted /3
  gates, load unchanged. Closes #51. 2 more tests (130 total).

## [0.22.13] - 2026-12-17

### Fixed
- Gate loading now rejects a finite `qhat` whose `n_calibration`
  is below `ceil(1/alpha) - 1`, the smallest calibration size that
  can support a finite threshold at that `alpha`; `calibrate`
  writes an infinite (null, always-abstain) threshold below it, so
  a finite one is a hand-edit claiming coverage the calibration
  set cannot back, and it previously loaded and emitted. The
  Mondrian mirror is checked too: a finite `per_label_qhat[label]`
  requires `per_label_n[label]` at or above the same minimum. The
  `ValueError` names the fields, and the CLI exits 1 with nothing
  on stdout, like any other bad gate; boundary-size, null-qhat,
  weighted /3 and valid /1, /2 gates load unchanged. Closes #49.
  2 more tests (128 total).

## [0.22.12] - 2026-12-17

### Fixed
- Score-mode gates must now list `labels` as exactly
  `["correct", "incorrect"]` on load. Any other list previously
  loaded, and decide then emitted `correct`, a label the gate did
  not list, so anything reading `gate.labels` disagreed with what
  decide actually emits; `calibrate` never writes another label set
  for `mode: "score"`. The `ValueError` names the fields, and the
  CLI exits 1 with nothing on stdout, like any other bad gate;
  valid /1, /2 and /3 gates load unchanged, including a probs-mode
  gate whose labels happen to be `["correct", "incorrect"]`.
  Closes #48. 2 more tests (126 total).

## [0.22.11] - 2026-12-17

### Fixed
- `labels` must now be non-empty with every entry a non-empty,
  unpadded string on load. An empty list, empty string, or padded
  label previously loaded, and the gate then decided against a label
  set that did not match its calibration (an empty list still emitted
  a label it did not list); `calibrate` never writes any of these.
  The `ValueError` names the field and entry index, and the CLI exits
  1 with nothing on stdout, like any other bad gate; valid /1, /2 and
  /3 gates, including labels with internal spaces, load unchanged.
  Closes #47. 2 more tests (124 total).

## [0.22.10] - 2026-12-17

### Fixed
- `calibration_top_prob_mean` must now lie within the range of
  `calibration_top_prob_quantiles` on load (small epsilon for float
  rounding). The mean of the calibration top-probs cannot lie outside
  their own quantiles, so a value outside is a hand-edit that silently
  corrupted the shift check, whose mean-shift term compares the live
  mean against this stored baseline. The `ValueError` names the field
  and the quantile range, and the CLI exits 1 with nothing on stdout,
  like any other bad gate; valid /1, /2 and /3 gates, including
  degenerate all-equal top-probs with the mean at a bound, load
  unchanged. Closes #46. 2 more tests (122 total).

## [0.22.9] - 2026-12-17

### Fixed
- `format` and `class_conditional` must now agree on load: /2
  requires `class_conditional: true`, /1 and /3 require it false or
  absent. A Mondrian gate with the flag flipped or deleted previously
  loaded as a marginal gate, silently using the pooled threshold, and
  a /1 gate with the flag set loaded as class-conditional. A
  non-boolean value (e.g. `"yes"`) is now rejected instead of coerced.
  The `ValueError` names the fields and the CLI exits 1 with nothing on
  stdout, like any other bad gate; valid /1, /2 and /3 gates load
  unchanged. Closes #44. 3 more tests (120 total).

## [0.22.8] - 2026-12-17

### Fixed
- `calibration_top_prob_quantiles` must now be exactly 101
  non-decreasing points on load, as written (0%..100%). An empty,
  short, long, or decreasing list previously loaded silently and
  corrupted the shift check's baseline comparison. The `ValueError`
  names the field plus the actual length, or the first decreasing
  entry; equal neighbours and valid /1, /2 and /3 gates load
  unchanged, and the CLI exits 1 with nothing on stdout, like any
  other bad gate. Closes #43. 2 more tests (117 total).

## [0.22.7] - 2026-12-17

### Fixed
- `calibration_top_prob_mean` and `calibration_top_prob_quantiles`
  entries outside [0, 1] are now rejected on load. Both are
  statistics of top-label probabilities, so a finite value always
  lies in [0, 1]; outside that range is a hand-edit error that
  silently corrupts the shift check, which compares live means and
  quantiles against these. The `ValueError` names the field (and the
  entry index for the quantiles) and the CLI exits 1 with nothing on
  stdout, like any other bad gate. Boundaries 0 and 1 load, as do
  valid /1, /2 and /3 gates. Closes #41. 2 more tests (115 total).

## [0.22.6] - 2026-12-16

### Fixed
- Finite `qhat` and `per_label_qhat` values outside [0, 1] are now
  rejected on load. `qhat` is a quantile of `1 - p(label)`, so a
  finite value always lies in [0, 1]; `null` (infinite) still loads.
  A negative value made the entry threshold `1 - qhat` exceed 1 so
  nothing entered the prediction set, and a value above 1 admitted
  everything -- a hand-edit error that previously loaded silently.
  The `ValueError` names the field (and the label for per-label
  entries) and the CLI exits 1 with nothing on stdout, like any
  other bad gate. Boundaries 0 and 1 load unchanged, as do valid
  /1, /2 and /3 gates. Closes #39. 2 more tests (113 total).

## [0.22.5] - 2026-12-16

### Fixed
- On class-conditional (Mondrian) gates, `Gate.from_dict` now rejects
  `per_label_qhat` or `per_label_n` maps whose key set differs from
  `labels` (extra or missing keys) with a `ValueError` naming the
  field and offending label(s), and the CLI exits 1 with nothing on
  stdout like any other bad gate. Valid /1, /2 (matching keys), and
  /3 gates load unchanged. Closes #37. 2 more tests (111 total).

## [0.22.4] - 2026-12-16

### Fixed
- Duplicate entries in a gate's `labels` list are now rejected on
  load. Calibration never produces duplicate labels, so a gate with
  `"labels": ["A", "A"]` is a hand-edit error (and per-label lookups
  would be ambiguous if it loaded): `Gate.from_dict` raises a
  `ValueError` naming the field and the duplicated label, and the
  CLI exits 1 with nothing on stdout, like any other bad gate.
  Valid /1, /2 and /3 gates load unchanged. Closes #35. 2 more
  tests (109 total).

## [0.22.3] - 2026-12-16

### Fixed
- Entry types inside gate container fields are now validated on
  load. `labels` and `warnings` entries must be strings and
  `per_label_n` values must be non-negative integers (bool
  rejected, same as `n_calibration`); previously a hand-edited
  gate with `"labels": [1, 2]`, `"warnings": [42]`, or
  `"per_label_n": {"A": "many"}` loaded without error. The
  `ValueError` names the offending field and the CLI exits 1
  with nothing on stdout, like any other bad gate. Valid /1, /2
  and /3 gates load unchanged. Closes #33. 2 more tests
  (107 total).

## [0.22.2] - 2026-12-16

### Fixed
- Non-finite numbers in a gate file are now rejected on load.
  Python's `json` accepts `NaN`/`Infinity` literals, so a
  hand-edited gate with `"qhat": NaN` loaded cleanly and then
  decided with always-false NaN comparisons. `qhat` (infinite is
  stored as null), `calibration_top_prob_mean`, each
  `calibration_top_prob_quantiles` entry, and each
  `per_label_qhat` entry must now be finite when present; the
  `ValueError` names the field and the CLI exits 1 with nothing
  on stdout, like any other bad gate. Closes #32. 2 more tests
  (105 total).

## [0.22.1] - 2026-12-16

### Fixed
- A gate file with a known `format` but missing or mistyped fields
  now fails like any other bad gate (`error: ...` on stderr, exit 1,
  nothing on stdout) instead of a `KeyError` traceback or loading a
  string `alpha`. `Gate.from_dict` checks the required fields and
  their basic types (alpha in (0, 1), non-negative integer
  `n_calibration`, `qhat` null or a number, `mode` score/probs, list
  `labels`, numeric calibration quantiles, list `warnings`) and the
  `ValueError` names the offending field. Valid /1, /2 and /3 gates
  load unchanged. Closes #30. 5 more tests (103 total).

## [0.22.0] - 2026-12-16

### Added
- `inspect --gate gate.json` summarises a gate without deciding:
  mode, alpha, tau, calibration n, labels, class-conditional and
  weighted flags, and stored warnings (`--json` for one JSON
  object, `--gate -` for stdin). Mondrian gates also show per-label
  tau and n; tau is null with an explanatory note on weighted gates
  (threshold depends on the test-point weight) and when calibration
  was too small for alpha. A bad gate file fails exactly as it does
  for `decide` (exit 1, nothing on stdout). Closes #29. 5 more
  tests (98 total).

## [0.21.0] - 2026-12-16

### Added
- `calibrate --out -` writes the gate JSON to stdout
  (`Gate.save("-")`), mirroring `--gate -`, so calibration pipes
  straight into a decision without a temp file:
  `calibrate cal.jsonl --out - | decide --gate - --score 0.97`.
  With `--out -` the stats payload goes to stderr so stdout stays a
  single parseable gate JSON document; file-path behavior is
  unchanged. Closes #27. 3 more tests (93 total).

## [0.20.0] - 2026-12-16

### Fixed
- `sweep --calibration - --input -` is now a usage error (exit 1,
  nothing on stdout, stderr names the conflict) detected before
  stdin is read, instead of the second read seeing an empty stream
  and reporting a misleading empty-input error. Single-stdin forms
  (`--calibration -` with a held-out file, or a calibration file
  with `--input -`) are unchanged. Closes #26. 2 more tests
  (90 total).

## [0.19.0] - 2026-12-16

### Added
- `--gate -` reads the gate JSON from stdin (`Gate.load("-")`),
  mirroring records stdin, so a gate can be piped into
  `decide` / `evaluate` / `check-shift` without a temp file.
  `--gate -` together with `--input -` is a usage error (exit 1,
  nothing on stdout) detected before stdin is read; invalid JSON on
  stdin fails exactly as a bad gate file does. Closes #25.
  3 more tests (88 total).

## [0.18.0] - 2026-12-16

### Added
- `sweep --weighted` / `sweep_alphas(..., weighted=True)`: the
  risk/coverage curve for weighted (covariate-shift) gates, which
  previously had no way to choose alpha under shift short of
  hand-rolling it. Calibration and held-out records must both carry
  `weight`; `--input` is required (in-sample weighted rows are not
  coverage evidence and are refused, mirroring `calibrate`).
  Weighted rows report `tau: null`, `always_abstains: null`, and
  `weighted: true` — the threshold depends on each test point's
  weight, so no fixed value is printed. Unweighted rows gain
  `weighted: false`. `--weighted --class-conditional` fails clearly
  (weighted Mondrian is not implemented). Equal weights reproduce
  the unweighted curve exactly. Closes #21. 4 more tests (85 total).

## [0.17.0] - 2026-12-16

### Added
- `check-shift --ks-threshold X --mean-shift-threshold Y`: tune the
  drift warning from the CLI instead of dropping to the library.
  Omitting both keeps the defaults (0.2 / 0.15) and today's output
  and exit codes. Each threshold must be in [0, 1]; nan/inf or
  out-of-range values are a usage error (exit 1, flag named on
  stderr, nothing on stdout), mirroring the `evaluate` thresholds.
  Closes #23.

## [0.16.0] - 2026-12-16

### Fixed
- `evaluate` now validates `--min-coverage`,
  `--min-per-label-coverage`, and `--max-selective-error` in [0, 1]
  before printing stats, mirroring `--min-emit-rate`. Previously
  `--min-coverage nan` passed CI silently (`coverage < nan` is
  False); nan/inf and out-of-range values are now a usage error
  (exit 1, flag named on stderr, nothing on stdout). Valid
  thresholds, including boundaries 0 and 1, behave exactly as
  before. Closes #22. 2 more tests (79 total).

## [0.15.0] - 2026-12-16

### Added
- `evaluate --min-emit-rate RATE`: exit 2 with a
  `FAIL: emit_rate X < RATE` line when the emit rate is below RATE,
  reported alongside any other gate failures. RATE outside [0, 1]
  (including nan/inf) is a usage error (exit 1, nothing on stdout).
  Closes #18. 4 more tests (77 total).

## [0.14.0] - 2026-12-16

### Added
- Weighted conformal calibration, opt-in (part 2 of #6):
  `calibrate --weighted` with per-record calibration weights and a
  required positive test-point likelihood ratio (`decide --weight`
  or per-record `weight`), new `conformal-gate/3` format with /1 and
  /2 gates still readable, CSV/JSONL weight support, and a seeded
  shift simulation in `examples/`. Marginal only; assumptions
  (known density ratios, covered support, unchanged Y|X) stated in
  the README. No fixed tau and no in-sample weighted metrics are
  reported. Contributed in #20 (piyushh62).
- Simulation verified locally: weighted coverage 0.936 (SE 0.004)
  vs unweighted 0.281 (SE 0.008) at alpha=0.1, seed 7, 3000 trials.
- 3 more tests (73 total): format round-trips incl. legacy, equal
  weights reduce to the unweighted threshold, zero/missing weight
  handling, weighted CSV CLI path.

## [0.13.0] - 2026-12-16

### Added
- `weighted_conformal_quantile` primitive (part 1 of #6): weighted
  split-conformal quantile with test-point mass at positive infinity,
  validation of finite nonnegative calibration weights and a positive
  finite test weight, exact reduction to the existing rank for equal
  weights, and exact rational accumulation for nonuniform weights.
  No gate format, CLI behavior, or guarantee changes yet.
  Contributed in #19 (piyushh62).
- 5 more tests (70 total): uniform-weight parity across n/alpha/scale,
  weighted order and test mass, zero weights and ties, scale
  invariance with large finite weights, invalid-input rejection.

## [0.12.0] - 2026-12-16

### Added
- `demo --alpha/--seed/--n` vary the simulated demo (held-out split
  uses seed + 1, `n` records per split); defaults unchanged, invalid
  alpha/n rejected, zero-emission selective error prints `n/a` in
  text mode. Contributed in #17 (AndresBarriosProgramacion26),
  closing #16.
- 3 more tests (65 total): custom parameters with metric parity and
  reproducibility, zero-emission demo, invalid parameter rejection.
  README test count corrected 60 -> 65.

## [0.11.0] - 2026-12-16

### Added
- `demo --json` prints the simulated demo metrics as one JSON object
  (`simulated: true`, alpha, held-out n, coverage, emit rate,
  selective error, marginal emitted error) for scripts; the default
  text demo is unchanged. Contributed in #15 (piyushh62), closing #14.
- 2 more tests (62 total): JSON validity and metric parity with the
  seeded evaluation, default text output unchanged.

## [0.10.0] - 2026-12-16

### Added
- Top-level `--version` flag prints `conformal-gate <version>` and
  exits 0 without a subcommand or gate file. Contributed in #13
  (AndresBarriosProgramacion26), closing #12.
- 1 more test (60 total): exact version output, zero exit, empty
  stderr via subprocess.

## [0.9.0] - 2026-12-16

### Fixed
- `evaluate --max-selective-error` no longer silently passes when no
  records emit: selective error is undefined at zero emits, so the
  gate now fails with exit 2 naming the emit count. Without the flag,
  behaviour is unchanged. Contributed in #11
  (HarshavardhanreddyR), closing #10.
- 4 more tests (59 total): all-abstain gate failure, all-abstain
  without the flag, defined-error thresholds, combined failures.

## [0.8.0] - 2026-12-16

### Added
- Batch `decide --input` prints a one-line summary on stderr after
  the decisions (`decide: N records, E emit, A abstain`). Stdout
  stays pure JSONL for pipes; exit codes unchanged, and the error
  path prints no summary. Summary counts asserted in the existing
  batch tests (55 total); README test count corrected 53 -> 55.

## [0.7.0] - 2026-12-16

### Added
- `evaluate --min-per-label-coverage X`: CI gate on per-label
  coverage, exit 2 naming every label below X with its n (small-n
  labels are visibly small-n, not silently exempt). Marginal
  `--min-coverage` could pass while a label sat at 0%; this is the
  gate that catches it. `evaluate` now reports every failed gate in
  one run instead of stopping at the first.
- 2 new tests (55 total): fail naming the under-covered label while
  marginal coverage passes, pass under a class-conditional gate, and
  no-flag behaviour unchanged.

## [0.6.0] - 2026-12-15

### Added
- Mondrian (class-conditional) calibration, opt-in for probs mode:
  `calibrate(..., class_conditional=True)` / `calibrate
  --class-conditional` (also on `sweep`). Each label gets its own
  quantile from records whose true label it is, so coverage holds per
  label instead of only marginally. Labels with too few calibration
  records for `alpha` (or never true in calibration) get an infinite
  threshold — never ruled out, always abstain — with a named warning;
  per-label counts under 100 warn as coarse. `evaluate` reports
  `per_label` coverage/emit/selective error for every gate, Mondrian
  or not, so an under-covered label is visible either way.
  Class-conditional gates save as format `conformal-gate/2`;
  `conformal-gate/1` gates still load.
- 7 new tests (53 total): marginal gate hiding a 0%-coverage label,
  class-conditional fixing it, too-small/never-true label abstention,
  score-mode rejection, /2 round-trip + /1 compatibility, CLI flag.

## [0.5.0] - 2026-12-15

### Added
- Stdin records: `--input -` (and `load_records("-")`) reads records
  from stdin, sniffing JSONL / JSON array / CSV from the content, so a
  judge export can pipe straight into any command. Empty stdin is an
  input error (exit 1), never a silent empty batch.
- 3 new tests (46 total): stdin JSONL batch, stdin CSV sniffing,
  stdin JSON array + empty-stdin error.

## [0.4.0] - 2026-12-15

### Added
- Batch decide: `conformal-gate decide --gate gate.json --input
  records.jsonl` (JSONL/JSON/CSV via `load_records`) prints one JSON
  decision per line, exit 0 if every record emits, 2 if any abstains,
  1 on input error with nothing partial on stdout (all records are
  decided before any output). Single-record `--score`/`--probs` mode
  unchanged.
- 5 new tests (43 total): batch all-emit / any-abstain exit codes, CSV
  batch input, no partial stdout on error, empty input.

## [0.3.0] - 2026-12-15

### Added
- CSV record input (`load_records` and therefore every CLI command):
  header row required; score mode `score,correct` (`correct` accepts
  true/false/1/0, case-insensitive; empty = unlabelled), probs mode
  `label` plus one `p_<label>` column per label. Extra columns are
  ignored; malformed rows raise with the line number, never silently
  skipped. Stdlib `csv` only.
- 6 new tests (38 total): both CSV modes, unlabelled rows, malformed
  rows/headers with line numbers, BOM, CLI calibrate from CSV.

## [0.2.0] - 2026-12-15

### Added
- Alpha sweep (`sweep_alphas` + `conformal-gate sweep`): risk/coverage
  curve over alpha (coverage, emit/abstain rate, selective and marginal
  emitted error, mean set size) evaluated on held-out records, for
  choosing alpha before shipping. Without held-out records the rows are
  flagged in-sample. Table output by default, `--json` for machines.
- 6 new tests (32 total): sweep ordering/dedup, coverage monotonicity
  in alpha, in-sample flagging, too-small-calibration row, CLI exit codes.

## [0.1.0] - 2026-12-15

### Added
- LAC split-conformal emit/abstain gate (`conformal_gate.core`):
  finite-sample-corrected quantile threshold at a chosen alpha,
  prediction sets, emit only on a singleton (score mode: `{correct}`),
  abstain reasons for empty/ambiguous/confidently-wrong sets.
- Two calibration modes: judge score + correctness, and per-label
  probabilities + label. Modes cannot be mixed.
- `evaluate`: empirical coverage, emit/abstain rate, selective error,
  marginal emitted error, mean prediction-set size.
- `check_shift`: heuristic drift warning (approximate KS + mean shift
  of top-label probabilities vs calibration). A warning means
  recalibrate; no warning is not proof of exchangeability.
- CLI (`conformal-gate`): `demo`, `calibrate`, `decide`,
  `evaluate` (with CI thresholds), `check-shift`. Exit 0 emit/pass,
  2 abstain/fail, 1 input error.
- Simulated-judge demo (`python -m conformal_gate.demo`), labelled
  simulated, plus a simulated example calibration/held-out pair.
- 26 deterministic unit tests; CI on Python 3.10-3.13 plus demo smoke.
  Stdlib only, no runtime dependencies.
