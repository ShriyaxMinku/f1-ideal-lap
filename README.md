# Norris Monza 2025 ideal-lap analysis

This project tests whether Lando Norris's eligible 2025 Monza qualifying laps contain a defensible theoretical gain over his 1:18.869 Q3 lap 20.

## Result

The primary Q3-only analysis uses 12 cyclic driving sections: six braking/corner complexes and the six straights between them. Its 80% minimum detectable gain (MDG) is **0.200 s**. It detects no gain over lap 20.

The defensible conclusion is:

> No gain over lap 20 at or above 0.200 s is resolved by the Q3-only section analysis. The earlier 77.050 s unconstrained result is selection bias, not an ideal-lap estimate.

For comparison:

| Analysis | Pieces | Calibrated λ | Observed gain | 80% MDG |
|---|---:|---:|---:|---:|
| All eligible laps | 31 | 0.14 s | 0.000 s | 0.275 s |
| All eligible laps | 12 | 0.13 s | 0.000 s | 0.275 s |
| Q3 only | 31 | 0.11 s | 0.000 s | 0.250 s |
| Q3 only | 12 | 0.10 s | 0.000 s | 0.200 s |

## Why the original result was rejected

Selecting the minimum of six noisy times independently at every mini-sector is biased low. The original 31-piece calculation produced an apparent 1.819 s gain and a 77.050 s lap, but it switched source lap 28 times.

A worst-case null test showed that unrestricted boundary noise could manufacture several seconds of gain. The final method replaces that deliberately pessimistic model with an empirical hold-out estimate:

\[
\sigma_b = k g_b,
\]

where `g_b` is the measured sample bracket at a boundary. The median non-reference value is `k = 0.11538`. Lap 20's self-projection value is excluded because lap 20 defines the reference path and is optimistically smooth.

## Method

1. Load the 2025 Monza qualifying session with FastF1.
2. Retain complete, accurate, green-track Norris laps and apply a transparent 107% quick-lap threshold.
3. Audit missing channels, sampling gaps and exact start/finish coverage.
4. Integrate speed in km/h over the official lap duration without normalising lap distances.
5. Project all eligible position traces monotonically onto lap 20's fixed X/Y reference.
6. Cross-correlate car-stream speed and position-derived speed; apply the common −0.02 s lag correction.
7. Detect six complexes on lap 20 and use fixed search partitions for the other laps.
8. Define each complex envelope from the earliest lift to the latest full-throttle exit across all laps.
9. Compare both a 31-piece measurement grid and a 12-piece cyclic section grid.
10. Calibrate the source-switch penalty λ using identical-truth null simulations with empirical boundary noise.
11. Inject known gains and report the smallest gain detected in at least 80% of 400 seeded trials.

## Cyclic seam

An ideal lap represents one hypothetical flying lap. The start/finish line is not a free place to splice unrelated laps: exit speed from Parabolica carries across the line into the approach to the first chicane. The dynamic programme is therefore cyclic. When the timing line is the computational seam, the source lap must remain continuous across it. When the 12-section grid is rotated to begin at a lift, any closure switch is charged the same λ penalty as every other allowed lift switch. This is a conservative treatment of the flying-lap boundary.

## Repository contents

- `01_monza_data_audit.ipynb` — complete narrated analysis with saved outputs.
- `analysis_utils.py` — pure numerical functions with explicit array and parameter inputs; no FastF1 import.
- `tests/test_analysis_utils.py` — synthetic unit tests plus an optional real-cache integration test.
- `requirements.txt` — exact Python-package versions used for reproduction.
- `pytest.ini` — test marker configuration.

## Environment

- Python 3.14
- FastF1 3.9.2
- Speed is always displayed in km/h.

Create and populate the local environment:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Populate the FastF1 cache once with network access by running the notebook normally. Subsequent verification can run offline.

## Tests

Run the synthetic tests without FastF1 or network access:

```bash
.venv/bin/python -m pytest -m "not integration"
```

Run the marked cache integration test explicitly:

```bash
RUN_FASTF1_INTEGRATION=1 F1_OFFLINE=1 \
  .venv/bin/python -m pytest -m integration
```

The tests cover:

- recovery of a known hold-out noise scale;
- below-MDG and above-MDG injection behaviour;
- complex detection count on a synthetic lap;
- allowed-switch-mask enforcement;
- high-λ no-switch behaviour;
- km/h distance integration;
- an optional real-cache check of Norris's lap 20 time.

## Offline notebook verification and HTML export

With a populated cache:

```bash
F1_OFFLINE=1 .venv/bin/jupyter nbconvert \
  --to notebook --execute 01_monza_data_audit.ipynb \
  --output 01_monza_data_audit.executed.ipynb \
  --ExecutePreprocessor.timeout=600

.venv/bin/jupyter nbconvert \
  --to html 01_monza_data_audit.executed.ipynb \
  --output 01_monza_data_audit.html
```

`F1_OFFLINE=1` makes the notebook call FastF1's offline cache mode after `Cache.configure()`.

## Limitations

- Position coordinates have no defensible direct conversion to metres.
- Position and car streams are sampled at approximately 0.24 s with occasional larger gaps.
- The reference path is derived from lap 20.
- Track evolution, tyre age and fuel differ across Q1, Q2 and Q3.
- Tow cannot be measured reliably from these channels and is not corrected.
- The reported 0.200 s MDG is for the predeclared Complex 5 lift-to-lift injection; sensitivity can vary by track section.
- A gain smaller than the MDG may exist; this analysis cannot resolve it reliably.

## Interview summary

The valuable result is not a faster synthetic lap. The initial method produced an exciting 1.819 s gain, but a null test falsified it. The analysis was rebuilt around empirical interpolation error, physically meaningful switch locations, cyclic continuity, penalised dynamic programming and injection-based sensitivity. The final pipeline honestly reports what the data can detect: no Q3 section-level gain of at least 0.200 s is resolved above lap 20.
