Dynemol-Agent: advisory thermal stagnation policy (after Tests 38/39)

Install at the project root, after Test 37, 38 reporting and Test 39 updates.
Replace only the Python modules supplied. No Fortran changes.

Normal thermalization keeps dt=0.2 fs, tau_T=0.1 ps, tau_P=0.05 ps,
600,000 integration steps. The conventional screening and adaptive scheduling
are unchanged. The former thermal-only automatic fine transition is removed.
The existing symmetric diagnostic (300 K, 0.2 fs standard regime, 20 ps
persistence, 3 boundaries, provisional 2.5 K progress threshold) now records
thermal_stagnation in completed adaptive records and prints an advisory, also
at budget stops and during resume. It does not change decisions. No automatic
recovery or parameter change is added for numerical failure.

The legacy propose/replay functions are preserved solely for the explicitly
invoked tools.intervention_branch experiment (its original scope and budget
restrictions are unchanged). The autonomous --replay CLI now reports diagnostic
boundaries, not proposed switches. Example:
python3 -m tools.autonomous_workflow --replay simulations/test38/thermalization/standard/adaptive/workflow_history.json

Offline tests:
python3 -m unittest discover -s tests -p 'test_physical_controller.py'
python3 -m unittest discover -s tests -p 'test_advisory_policy.py'
The five new tests and ten legacy physical-policy tests passed in the build
environment. The autonomous dispatch test uses a mocked pilot. Of 32 discovered
regression tests, 31 passed; one older reporting/duration test could not execute
because the locally available dependency snapshot lacked tools.thermal.
No MD run or end-to-end continuation validation was performed here.

Retrospective audit (recorded history, not re-simulation): no advisory in tests
34 or 35; no advisory on the available standard history of 36 even with the
legacy intervention decision treated as continue for this audit; test 38
advisories at 80, 90, 100, 110, 120, 130 ps, with the recorded pass at 160 ps.
Test 39 is an explicit fine regime and is outside this diagnostic's scope.
