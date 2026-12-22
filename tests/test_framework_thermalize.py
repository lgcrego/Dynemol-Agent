"""framework_thermalize: NVT window screening, segments and decisions (engine mocked)."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from dynemol_agent import framework_thermalize as ft
from dynemol_agent.errors import AgentError

ATOMS, T0, DT = 144, 300., .02          # ps between samples (100 steps x 0.2 fs)


def samples(duration, offset, *, t_mean=300., u_slope=0., seed=0):
    rng = np.random.default_rng(seed)
    t = offset + DT*np.arange(1, round(duration/DT)+1)
    T = t_mean + rng.normal(0, 20, len(t))
    U = -16. + u_slope*t + rng.normal(0, .5, len(t))          # drift in absolute time
    return t, T, U


def window(duration=20., **kw):
    w = ft.Window(duration, ft.SolidCriteria(), T0, ATOMS)
    return w, w.append(*samples(duration, 0., **kw))


def test_flat_window_passes():
    _, a = window()
    assert a['status'] == 'passes_screening', ft.failing(a)


def test_potential_energy_drift_fails():
    _, a = window(u_slope=-.1)                 # -2 eV over 20 ps = -14 meV/atom
    assert a['status'] == 'continue_relaxation'
    assert a['checks']['potential_energy'] is False and a['checks']['temperature'] is True


def test_temperature_offset_fails():
    _, a = window(t_mean=310.)
    assert a['checks']['temperature'] is False


def test_short_window_is_insufficient():
    w = ft.Window(20., ft.SolidCriteria(), T0, ATOMS)
    assert w.append(*samples(10., 0.))['status'] == 'insufficient_duration'


def test_window_keeps_only_the_trailing_span_and_needs_contiguity():
    w = ft.Window(20., ft.SolidCriteria(), T0, ATOMS)
    w.append(*samples(20., 0., u_slope=-.1))   # drifting start
    a = w.append(*samples(20., 20., seed=1))   # flat: only this remains in the window
    assert a['window']['first_sample_ps'] == pytest.approx(20.02)
    assert a['status'] == 'passes_screening'
    with pytest.raises(ValueError, match='Noncontiguous'):
        w.append(*samples(10., 50.))


def test_regime_steps_and_updates():
    r = ft.NVTRegime(10.)
    assert r.steps() == 50000 and 'pressure_relaxation_time' not in r.updates()
    with pytest.raises(ValueError):
        ft.NVTRegime(10.01).steps()


# --------------------------------------------------------------- thermalize
class Engine:
    """Mocks continuation, Dynemol, validation and observations per segment name."""

    def __init__(self, root, profile, stretch=1.05):
        self.root, self.profile, self.stretch, self.prepared = root, profile, stretch, []

    def prepare(self, previous, path, ff, *, duration_ps, steps, updates, system_kind):
        path.mkdir()
        self.prepared.append((path.name, previous.name, duration_ps, updates))
        return SimpleNamespace(ok=True, warnings=[], errors=[])

    def series(self, path, dt_fs, offset, criteria):
        duration = 20. if path.name.endswith('pilot') else 10.
        return samples(duration, offset, **self.profile.get(path.name, {}),
                       seed=len(self.prepared))

    def __enter__(self):
        self.patches = [patch.object(ft, 'prepare_continuation', side_effect=self.prepare),
                        patch.object(ft, 'run', side_effect=lambda path, launcher: None),
                        patch.object(ft, 'check_run', side_effect=lambda path: SimpleNamespace(ok=True, errors=[], warnings=[])),
                        patch.object(ft, 'bond_stretch', side_effect=lambda path, p, r: self.stretch),
                        patch.object(ft, 'segment_series', side_effect=self.series),
                        patch.object(ft, 'prepared_bonds', side_effect=lambda s: (np.array([[0, 1]]), np.array([1.4]))),
                        patch.object(ft, '_manifest', side_effect=lambda r: dict(
                            kind='framework', temperature_K=T0, atoms=ATOMS,
                            forcefield_files=['input.prm', 'COF.psf']))]
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()


@pytest.fixture
def root(tmp_path):
    relax = tmp_path/'relaxation/stage_01_relax'
    relax.mkdir(parents=True)
    (tmp_path/'relaxation/workflow_history.json').write_text(json.dumps(
        [dict(stage='stage_01_relax', status='completed', simulation_validated=True,
              directory=str(relax), duration_ps=2.)]))
    return tmp_path


def decision(root):
    return json.loads((root/'thermalization/final_decision.json').read_text())


def test_pilot_passes_then_check_passes(root):
    with Engine(root, {}) as e:
        ft.thermalize(root, 'launcher')
    d = decision(root)
    assert d['decision']['action'] == 'passes_screening' and d['final_time_ps'] == 20.
    assert [p[0] for p in e.prepared] == ['stage_00_pilot', 'production_check']
    assert d['production_check']['status'] == 'passes_screening'
    assert d['last_directory'].endswith('production_check')
    assert e.prepared[0][1] == 'stage_01_relax'


def test_extensions_until_the_window_passes(root):
    with Engine(root, {'stage_00_pilot': dict(u_slope=-.1)}) as e:
        ft.thermalize(root, 'launcher')
    d = decision(root)
    assert [p[0] for p in e.prepared][:3] == ['stage_00_pilot', 'stage_01_extension', 'stage_02_extension']
    assert d['final_time_ps'] == 40. and d['decision']['action'] == 'passes_screening'


def test_failed_check_is_repeated_once(root):
    profile = {'production_check': dict(t_mean=320.), 'production_check_02': dict(t_mean=320.)}
    with Engine(root, profile) as e:
        ft.thermalize(root, 'launcher')
    d = decision(root)
    assert [p[0] for p in e.prepared] == ['stage_00_pilot', 'production_check', 'production_check_02']
    assert d['production_check']['status'] != 'passes_screening' and len(d['checks']) == 2
    assert d['last_directory'].endswith('stage_00_pilot')     # thermalized endpoint, not the failed check
    assert d['total_check_ps'] == 20.


def test_repeated_check_can_pass(root):
    with Engine(root, {'production_check': dict(t_mean=320.)}) as e:
        ft.thermalize(root, 'launcher')
    d = decision(root)
    assert d['production_check']['status'] == 'passes_screening'
    assert d['last_directory'].endswith('production_check_02')


def test_budget_exhausted(root):
    profile = {name: dict(u_slope=-.1) for name in
               ['stage_00_pilot'] + [f'stage_{i:02d}_extension' for i in range(1, 11)]}
    with Engine(root, profile) as e:
        ft.thermalize(root, 'launcher')
    d = decision(root)
    assert d['decision']['action'] == 'stop_budget' and d['final_time_ps'] == 120.
    assert 'production_check' not in d


def test_broken_bond_stops(root):
    with Engine(root, {}, stretch=1.8):
        with pytest.raises(AgentError, match='topology broke'):
            ft.thermalize(root, 'launcher')
    assert (root/'thermalization/failure.json').is_file()


def test_finished_thermalization_is_not_overwritten(root):
    with Engine(root, {}):
        ft.thermalize(root, 'launcher')
        with pytest.raises(ValueError, match='finished'):
            ft.thermalize(root, 'launcher')


def test_run_all_dispatches_a_framework_run(tmp_path):
    from dynemol_agent import liquid_workflow as lw
    (tmp_path/'preparation.json').write_text(json.dumps(dict(kind='framework')))
    launcher = tmp_path/'launcher.sh'
    launcher.write_text('#!/bin/bash\n')
    assert lw.is_framework(tmp_path)
    with patch('dynemol_agent.framework_thermalize.run_pipeline', return_value='ran') as rp:
        assert lw.run_all(tmp_path, launcher=launcher) == 'ran'
    rp.assert_called_once()
    with pytest.raises(ValueError, match='prepare-framework'):
        lw.run_all(tmp_path, launcher=launcher, prepare_kwargs=dict(smiles='C'))


def test_pipeline_relaxes_thermalizes_and_hands_off(tmp_path):
    calls = []

    def relax(root, launcher, settings):
        calls.append('relax')
        d = root/'relaxation/stage_01_relax'
        d.mkdir(parents=True)
        (root/'relaxation/workflow_history.json').write_text(json.dumps(
            [dict(stage='stage_01_relax', status='completed', simulation_validated=True,
                  directory=str(d), duration_ps=2.)]))

    with Engine(tmp_path, {}), patch.object(ft, 'relax', side_effect=relax), \
         patch('dynemol_agent.liquid_workflow._hand_off', side_effect=lambda r, w: calls.append('hand_off')):
        s = ft.run_pipeline(tmp_path, 'launcher')
        assert calls == ['relax', 'hand_off'] and s['total_md_ps'] == 2. + 20. + 10.
        calls.clear()
        ft.run_pipeline(tmp_path, 'launcher')          # finished phases are skipped
        assert calls == []                              # as for liquids: production-input rewrites it
