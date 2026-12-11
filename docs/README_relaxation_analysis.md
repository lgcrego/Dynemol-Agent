# Advisory relaxation analysis (prototype)

Install NumPy and SciPy in the existing Dynemol-Agent Python environment. Copy the new `tools/` and `tests/` files into the repository root. No existing controller, Fortran, or convergence code is replaced. Run `python3 -m unittest discover -s tests -p test_relaxation_analysis.py -v`.

Replay a single regime (supply the pilot and latest adaptive history, not duplicate earlier snapshots):

```
python3 -m tools.replay_relaxation path/to/pilot/workflow_history.json path/to/adaptive/workflow_history.json --target 300 --output relaxation_replay.json
```

The pilot history is optional, not fabricated when missing. `tools.validate_relaxation_histories` reproduces the included results with the original upload filenames in a directory (including test26/27 tar archives). It replays each prefix independently; standard and fine branches are never pooled. The JSON contains the old and new classifications, slopes and diagnostics at every boundary. The archive filenames are listed inside the results. Histories 28–32 have execution logs but no compatible full stage-block history in the supplied archive; earlier systems without compatible histories cannot be validated here.

## Design

Use entire-stage non-overlapping block means, not rolling assessment means. Coarsen contiguous integral groups to equal block duration; discard incomplete prefix and stop at incompatible widths or gaps. Reject unequal sample counts per original block. Reset on changes in recorded thermostat, target, pressure, coupling times or timestep. Supply one physical regime per replay. No future data is used. Default 20 ps short / 40 ps long / up to 80 ps fit windows, 5 K target band, 0.125 K/ps plateau equivalence margin, and 1 K/ps descriptive rapid approach threshold. The 40 ps window requires at least 8 blocks; the short window at least 5. These are proposed prototype settings, not universal material constants.

Signed imbalance (sign determined by recent mean) is regressed against time. Approximate 95% slope intervals use a Newey-West HAC covariance and t critical value. Classification: near_target is a temperature diagnostic only; slowly_approaching includes resolved recent recovery when long window is inconclusive; stagnating requires long-window equivalence and no resolved recent drift; conflicting/insufficient evidence is undetermined. A target crossing suppresses trend-based extrapolation. The physical convergence assessment is separate and unchanged.

Compare constant, linear, and fixed-target exponential models on identical observations using Gaussian working-likelihood AICc (residual variance counted). Check two different windows, AICc preference >=2, finite identifiable timescale, approximate log-tau uncertainty, residual lag-1 correlation <0.7 in absolute value, and a factor <=2 between timescales. AICc is descriptive under correlated residuals, and HAC intervals are approximate, especially with few blocks; no formal statistical coverage or validated prediction claim is made. Report rejected candidates and reasons separately from supported advisory tau. A remaining-time estimate refers to the recent-average temperature entering its band, not the completion of convergence checks. No extrapolation changes the budget automatically.

## Retrospective results

See replay_summary.txt and replay_results.json: 94 decision boundaries across 11 distinct available histories/regimes, including five molecular species in Tests 33–40 (acetonitrile, glycerol, DMSO, ethanol, cyclohexane) and legacy ACN Tests 26–27. Pilot boundaries included when available. Tests 34,35,40 lack supplied pilot history; missing early evidence is reported as undetermined. Test39 is too short for a 40 ps trend. This is retrospective calibration, not independent prospective validation. Synthetic unit tests verify exponential warming/cooling, linear drift, plateaus, departure, near target, noise, crossing, insufficient data, gaps, invalid data, coarsening, regime reset and arbitrary target. The 13 test methods pass.

Cyclohexane at 120 ps: long slope -0.5184 K/ps (approx CI -0.5983 to -0.4385), short slope -0.3400 K/ps (-0.4692 to -0.2108). Candidate tau 69.15 ps (80 ps fit) and 87.90 ps (40 ps fit). The broad fit fails residual check (lag-1 0.862), so no supported tau or remaining time is released. Ethanol plateau at 120 ps is stagnating; 140 ps shows renewed approach; no exponential time accepted. DMSO at 60 ps gives supported advisory tau 32.2 ps, later windows withhold tau. No controller integration yet.
