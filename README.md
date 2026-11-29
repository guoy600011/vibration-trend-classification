# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty "Vibration Trend Classification and Onset
Estimation". A single-file Python 3 program (`main.py`, standard library
only) that classifies a vibration-style time series into one of
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or
`insufficient_data`, and estimates the onset time of a change.

## How it runs

`main.py` reads every `<id>.in` file in `MAKEFUN_INPUT_DIR` (default
`/input`) — a JSON object `{"timestamps": [...], "values": [...]}` — and
writes `<id>.out` in `MAKEFUN_OUTPUT_DIR` (default `/output`): one JSON
line with exactly the keys `label` and `onset_time` (a number for change
labels, `null` otherwise). Output is deterministic: the same input always
produces byte-identical output.

## Method

All analysis is done in log-value space.

1. **Preparation.** A low floor/inactive cluster is split off by the
   largest multiplicative gap in the sorted values (with undo rules for
   baseline-plus-bump shapes and for duty-cycle regimes whose two levels
   both span the series). Isolated glitches are flagged only when they
   are extreme *and* level-isolated, so duty-cycle readings survive.
   Rules A and B (fewer than 15 active readings; active span under 14
   days) return `insufficient_data` immediately.
2. **Step / rise scan on two substrates.** A prefix-sum scanner fits
   constant, hinge (continuous linear), and continuous quadratic segment
   models at every split of a decimated, median-smoothed series. The same
   scan runs on an upper-envelope series (rolling q80), which tracks the
   main operating level of duty-cycle series whose median flips between
   levels. Candidates are validated in SSE order with guards: the upper
   envelope must actually move (rejects duty-mix changes), the pre
   segment must not already be rising, the post segment must persist at
   the new level (its lower quartile included, so a few tail readings
   cannot fake a step), a small step must exceed the segments' own
   wander range, and a rise must keep climbing after the kink. A step
   whose post segment keeps climbing is reclassified as a rise.
3. **Spike scan.** Runs of elevation above a robust threshold are sought
   on three substrates (rolling median, lightly smoothed median, upper
   envelope); a candidate must recover toward baseline and stay
   recovered to the end of the series, which rejects steps, rises, and
   restart transients.
4. **Onset refinement.** Steps use the split of maximum local contrast
   (with a persistence check so transients cannot win), walked back over
   any ramp readings. Rises use the last reading still touching the
   baseline's upper envelope after which the series stays departed, with
   the local climb extrapolated back toward the baseline level. Spike
   onsets walk back over the raw readings to the first elevated one.
5. **Rule C.** A clear upward departure confined to the very end of the
   series (2–5 elevated readings, midpoint condition under 7 days) and
   other unconfirmable tail departures return `insufficient_data`.

Confirmation minima from the spec (≥6 pre-onset readings spanning ≥10
days, ≥7 post-onset readings spanning ≥14 days) are checked on the
active timestamps before any change label is returned.

## Validation

- Public dev set shipped with the competition kit: **8/8** cases pass
  under the kit's own checker.
- A synthetic harness implementing the spec (all five labels,
  insufficient rules A/B/C, floor blocks and duty cycles, glitches,
  restart transients, cycles, correlated and heavy-tailed noise) scores
  roughly **76–78%** across 500-case seeds, with per-label rates around
  90%+ for `insufficient_data` and `no_change`, ~75% for `step_stable`
  and `spike_recovery`, and ~60% for `sustained_rise` (mostly onset
  precision on slow rises).
- Runtime: ~1 ms per typical case locally; a 30,000-reading worst case
  completes in well under 0.3 s locally, far inside the 1.2 s per-case
  cap. Peak memory is a few MB.
