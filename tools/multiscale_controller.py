"""Causal relaxation diagnostics and bounded scheduling; no MD parameter changes."""
from math import ceil, floor, isfinite, isclose
from .controller import decide
from .controller_lag import decide_adaptive

POLICY_VERSION = 'multiscale-v1'
SUMMARY_BLOCK_PS = 0.5


def summary_block_count(duration_ps):
    """Use a common fine block grid for variable-length adaptive stages.

    The analysis still coarsens to the pilot/legacy block width. If a custom
    duration is off the supported grid, preserve the old summary convention.
    """
    n = round(duration_ps / SUMMARY_BLOCK_PS)
    return n if n >= 1 and isclose(n*SUMMARY_BLOCK_PS, duration_ps, abs_tol=1e-8, rel_tol=0.) else 5


def relaxation_report(records, elapsed_ps, target=300.):
    # Import lazily: a missing diagnostic dependency must not stop MD.
    try:
        from .relaxation_analysis import analyze, history_blocks, Settings
        if any(r['start_time_ps']+r['duration_ps'] > elapsed_ps+1e-8 for r in records):
            raise ValueError('History extends beyond current decision boundary')
        t, y = history_blocks(records)
        result = analyze(t, y, Settings(target=target))
        result['blocks'] = len(t)
        if len(t) >= 2:
            end = t[-1] + (t[-1]-t[-2])/2
            lag = max(0., elapsed_ps-end)
            result.update(analysis_end_ps=end, analysis_lag_ps=lag)
            if result['remaining_ps'] is not None:
                result['remaining_ps'] = max(0., result['remaining_ps']-lag)
        # Ensure persistence cannot fail on a nonfinite diagnostic.
        import json
        json.dumps(result, allow_nan=False)
        return result
    except (ImportError, KeyError, ValueError, TypeError, IndexError, ArithmeticError, RuntimeError) as exc:
        return dict(classification='undetermined', reason=f'Relaxation analysis unavailable: {exc}',
                    tau_ps=None, remaining_ps=None, unavailable=True)


def choose(assessment, *, elapsed_ps, density_range, trends, policy, lag_policy,
           records, target=300., dt_fs=None):
    """Keep raw Kalman trends; use long-term evidence for internal scheduling.

    Local departure prompts short reassessment even during long-term approach.
    Before sufficient long-term history exists, use local directional evidence,
    not the old local stagnation label. Forecasts never affect the decision.
    """
    args = dict(simulation_validated=True, elapsed_ps=elapsed_ps, density_range=density_range)
    baseline = decide(assessment, policy=policy, **args)
    if baseline.action == 'stop_validation':
        return baseline, dict(policy_version=POLICY_VERSION, classification='undetermined',
                              reason='Numerical/thermal validation takes precedence', tau_ps=None, remaining_ps=None)
    report = relaxation_report(records, elapsed_ps, target)
    effective = dict(trends)
    local = dict(trends.get('temperature_internal_K', {}))
    old_label = local.get('classification')
    label = report['classification']
    why = 'multiscale classification'
    if old_label == 'departing' and label != 'departing':
        label, why = 'departing', 'local departure prompts short reassessment'
    elif label == 'undetermined' and old_label in ('approaching', 'near_target'):
        label, why = old_label, 'local evidence while long-term trend is unresolved'
    error = report.get('recent_error_K')
    if why == 'local evidence while long-term trend is unresolved' or error is None or not isfinite(error):
        error = local.get('mean_error', 0.)
    effective['temperature_internal_K'] = dict(local, classification=label, mean_error=error)
    report.update(policy_version=POLICY_VERSION, scheduling_classification=label,
                  scheduling_reason=why, kalman_classification=old_label,
                  authorized_remaining_ps=max(0., policy.maximum_time_ps-elapsed_ps))
    if dt_fs is not None and isfinite(dt_fs) and dt_fs>0 and report.get('remaining_ps') is not None:
        needed = ceil(report['remaining_ps']*1000/dt_fs)
        available = floor(report['authorized_remaining_ps']*1000/dt_fs+1e-7)
        report.update(estimated_steps_to_band=needed, estimated_budget_shortfall_steps=max(0, needed-available))
    if baseline.action == 'passes_screening':
        return baseline, report
    decision = decide_adaptive(assessment, trends=effective, policy=policy, lag_policy=lag_policy, **args)
    return decision, report


def print_relaxation(report):
    print(f"  Long-term internal trend: {report['classification']} ({report['reason']})", flush=True)
    if 'scheduling_classification' in report:
        print(f"  Scheduling trend: {report['scheduling_classification']} ({report['scheduling_reason']})", flush=True)
    if report.get('tau_ps') is not None:
        print(f"  Advisory relaxation time: {report['tau_ps']:.3g} ps; estimated time to temperature band: {report['remaining_ps']:.3g} ps (not a convergence or budget decision).", flush=True)
        if 'estimated_steps_to_band' in report:
            print(f"  Estimated steps to band: {report['estimated_steps_to_band']:,}; estimated shortfall versus authorized budget: {report['estimated_budget_shortfall_steps']:,} steps.", flush=True)
