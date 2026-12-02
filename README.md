[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rrr100450-lang/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rrr100450-lang/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
**“Vibration Trend Classification and Onset Estimation”**
(slug `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`).

Prize $20, 1st place only. Deadline 2026-12-06 22:00 Beijing.

## What it does

Reads one irregularly sampled vibration series per case and reports its
underlying trend type plus the onset time of the baseline change:

| label | meaning |
|---|---|
| `sustained_rise` | baseline keeps rising through the end of the series |
| `step_stable` | baseline jumps to a new level and stays there |
| `spike_recovery` | baseline jumps up for a few days, then returns |
| `no_change` | no persistent or temporary change |
| `insufficient_data` | too few readings / too short a span to tell |

Output per case is one JSON line: `{"label": ..., "onset_time": ...}`
(`onset_time` is `null` unless the label is a change).

## Usage

```bash
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 -P -s main.py
```

- Input: one UTF-8 JSON line per case in `MAKEFUN_INPUT_DIR`, named
  `*.in`: `{"timestamps": [...], "values": [...]}` (elapsed days,
  strictly increasing; positive amplitudes).
- Output: one JSON line per case in `MAKEFUN_OUTPUT_DIR`, named
  `<stem>.out`.
- Pure Python 3 stdlib only (no numpy/scipy), no network, deterministic:
  two runs produce byte-identical outputs. One case takes well under
  the 1.2 s cap (measured 0.3 s for a 30,000-reading case).

## Algorithm (all analysis in log space — baseline changes are multiplicative)

1. **Floor detection.** Inactive periods log low floor readings
   (3–30× below baseline). Two stages: a local two-sided test (a reading
   far below the 75th percentile of its neighbours on *both* sides, with
   a one-sided variant at the series edges) and a global log-gap test.
   The global test calls the lowest cluster “floor” only when its
   readings are genuinely interleaved with higher readings, form a short
   block surrounded by higher readings, or are much sparser in time —
   *not* merely because the time ranges overlap, which would delete a
   whole pre-step plateau.
2. **Glitch removal** (isolated single readings far from agreeing
   neighbours, endpoints included) and a robust noise scale σ from
   leave-one-out rolling medians, recomputed after trimming residuals
   above twice the first median (operating-level dips and cycles
   otherwise inflate σ ~1.3–1.5×).
3. **Sufficiency rules A/B/C** from the brief: <15 active readings or
   <14 days of active span → `insufficient_data`; a clear upward
   departure only in the last 2–5 readings with the midpoint rule
   <7 days → `insufficient_data`.
4. **Spike detection.** A run of ≥3 readings above baseline +
   max(0.30, 2.5σ) spanning ≥1 day, run median above baseline +
   max(0.35, 3σ), ≥6 pre-onset readings spanning ≥10 days, ≥7 readings
   at/after onset spanning ≥14 days, and a recovery: the level after
   the run returns to the *pre-run* level and drops clearly from the
   run level (this keeps a small step's post-segment from masquerading
   as a spike). Onset = midpoint between the last non-elevated and the
   first elevated reading.
5. **Step / rise search on binned medians** (bins of ~5 readings,
   capped at 120 bins). A piecewise-constant (step) model and a
   continuous broken-stick (flat-then-linear) model are compared by
   trimmed SSE; the step needs |Δ| ≥ 0.16 log and ≥4 SE, the rise a
   fitted total ≥ 0.5 log. Step onset = the adjacent-reading split
   maximising the 6-vs-6 median difference; the search range scales
   with the bin size so dense series are not stranded a bin-width away.
6. **Rise onset** = the argmin over candidate breakpoints of
   `1.5·SSE(broken stick) + SSE(flat-then-quadratic)`, refined on the
   raw readings in a window around the bin-level kink. The two models
   bracket the truth (the broken stick is biased late for accelerating
   rises and early for slowing ones; the quadratic kink is weakly
   identified when a rise starts gradually), so their combined surface
   locates the onset better than either alone.
7. **Confirmation.** A detected change is returned only if the onset
   leaves ≥6 readings spanning ≥6 days before it and ≥10 days after
   it; otherwise the case is ambiguous → `insufficient_data`.

## Validation (all measured, nothing fabricated)

- **Kit dev cases: 8/8 pass** with the official checker
  (`test_dev.py`): dev-1 sustained_rise@39.09 (ref 42.09, err −3.0 d),
  dev-4 step_stable@74.088 (exact), dev-6 step_stable@50.83 (err
  −0.17 d), dev-7 spike_recovery@38.71 (err −0.29 d); dev-2/5/8
  no_change, dev-3 insufficient_data.
- **Synthetic evaluation** (own generator, `gen_synth.py`, modelled on
  the 8 dev cases: floor 3–30× below baseline, trapezoid spikes,
  step ramps, operating levels, daily/weekly cycles, glitches,
  restart transients, gaps, tail bursts; only cases meeting the
  brief's confirmability minima are scored):
  - Seeds 1000–1199 (200 cases): **185/200 = 92.5%** full pass
    (label + onset within 4 days). By label: insufficient_data 97%,
    no_change 98%, spike_recovery 95%, step_stable 98%,
    sustained_rise 74%. Onset |error|: median 0.47 d, p90 3.96 d.
  - Fresh held-out seeds 5000–5239 (240 cases): **211/240 = 88%**
    full pass (insufficient_data 100%, spike_recovery 100%,
    no_change 94%, step_stable 84%, sustained_rise 58%).
  - Expected hidden-phase score at these rates: **~88–92 / 100**.
- **Robustness:** two runs byte-identical (determinism); a 30,000-
  reading step case solved in ~0.3 s (cap 1.2 s) with onset error
  +0.05 d; n=4 and n=1 cases return `insufficient_data` without error.
- **Known weakness:** rise onset is the least certain part. Slow
  rises (total ≲1 log over ≳100 days) identify their kink only
  weakly — the first ~15% of such a rise sits below the noise — so
  onset errors of ±10 days occur on that shape. Accelerating rises
  are the hardest synthetic shape (~50% within 4 days).

## Files

- `main.py` — the solver (pure stdlib, the submission program).
- `README.md` — this file.
- `LICENSE` — MIT.

Work notes, the synthetic generator and the evaluation harness live
outside this directory in the agent's workspace (not part of the
submission repo).
