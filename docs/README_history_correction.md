History reconstruction correction

Forward grouping fixes alternating loss of history when 4 ps pilot blocks are combined with 2 ps adaptive blocks. Exact weighted means are used; incomplete trailing groups are withheld (2 ps lag at odd 10 ps decision boundaries). The replay reports analysis_end_ps and analysis_lag_ps. The next boundary reuses the trailing blocks. No interpolation or extrapolation of block means. A gap or incompatible grouping can reset history; this patch does not solve arbitrary block schedules without raw samples. Forecasts remain advisory, refer to reaching the rolling mean tolerance, and are not convergence guarantees.

Run python3 -m unittest discover -s tests -p test_relaxation_analysis.py -v (14 passed).
Run python3 -m tools.validate_relaxation_histories simulations --output replay_corrected.json.
The uploaded archive contains 46 boundaries in 5 regimes, 4 species (tests 35, 36, 38, 40). Earlier ACN and test39 histories and the test40 extension are absent. The broader discovery ran 97 tests with 14 errors; full runtime validation requires external dependencies and fixtures.
No controller integration, model thresholds or Fortran changes.
