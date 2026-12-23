"""NVT relaxation and thermalization of periodic frameworks (prepared by prepare-framework).

Organic frameworks stay in NVT at the given cell: Dynemol's bonded terms add no
virial, so the pressure of a bonded solid is not defined. All segments use the
atomic Berendsen thermostat, dt 0.2 fs and tau_T 0.1 ps (the production settings).

  relax       2 ps from the prepared input and its Maxwell-Boltzmann velocities;
              absorbs the first relaxation from the reference geometry, not screened
  pilot       20 ps
  extensions  10 ps each, until the trailing 20 ps window passes or the budget
              (120 ps including the pilot) is used
  check       10 ps, screened on its own 10 ps window; if it fails, one more 10 ps
              check continues from it

Screening (five equal blocks over the window), from ancillary.trunk/nuclear_dyn.dat:
  temperature       |mean - T| <= 5 K, 2 SE <= 5 K, drift <= 5 K
  potential energy  2 SE <= 1 meV/atom, drift <= 1 meV/atom
A drift over its limit passes if within 2 sigma of its noise and below 3 x the limit.
Every segment is also validated: Dynemol run checks, total = kinetic + potential,
reported against reconstructed temperature, and bond integrity (every prepared bond
shorter than 1.5 x its prepared length). Passing is an operational screen, not a
proof of equilibrium.
"""
from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from . import framework as F
from . import report
from .analysis import NUCLEAR, read_series, stage_thermal_series
from .continuation import prepare_continuation, read_final_frame
from .dynemol import run
from .equilibration import Criteria, block_statistics
from .errors import AgentError
from .report import out
from .run_validation import check_run
from .workflow_history import save_history, timestamp, update_stage

STAGE = 'thermalize'


@dataclass(frozen=True)
class NVTRegime:
    duration_ps: float
    dt_fs: float = .2
    thermostat_ps: float = .1
    log_step: int = 100
    frame_step: int = 1000

    def steps(self):
        exact = 1000*self.duration_ps/self.dt_fs
        n = round(exact)
        if (n <= 0 or not math.isclose(n, exact, rel_tol=0, abs_tol=1e-7)
                or n % self.log_step or n % self.frame_step):
            raise ValueError(f'{self.duration_ps} ps at {self.dt_fs} fs is not a whole number of output strides')
        return n

    def updates(self):
        return dict(thermal_relaxation_time=self.thermostat_ps,
                    mm_log_step=self.log_step, mm_frame_step=self.frame_step)


@dataclass(frozen=True)
class SolidCriteria:
    temperature_error_K: float = 5.
    temperature_drift_K: float = 5.
    potential_eV_per_atom: float = .001
    bond_stretch: float = 1.5
    atomic_consistency_K: float = .1
    energy_tolerance_eV: float = 5.1e-5
    blocks: int = 5
    min_block_ps: float = 1.
    drift_significance: float = 2.
    drift_cap_factor: float = 3.


@dataclass(frozen=True)
class SolidSettings:
    relax: NVTRegime = NVTRegime(2.)
    pilot: NVTRegime = NVTRegime(20.)
    extension: NVTRegime = NVTRegime(10.)
    check: NVTRegime = NVTRegime(10.)
    maximum_ps: float = 120.
    window_ps: float = 20.
    check_repeats: int = 1
    run_check: bool = True
    criteria: SolidCriteria = field(default_factory=SolidCriteria)


def _dump(path, value):
    tmp = Path(str(path)+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


# ------------------------------------------------------------------ bonds
def prepared_bonds(structure):
    """Bonds of the prepared structure (periodic graph) and their lengths."""
    cell = F.read_pdb(structure)
    nb = F.bond_graph(cell)
    pairs = np.array(F.periodic_bonds(nb))
    return pairs, _lengths(cell.xyz, np.diag(cell.M), pairs)


def _lengths(xyz, box, pairs):
    d = xyz[pairs[:, 1]] - xyz[pairs[:, 0]]
    d -= box*np.round(d/box)
    return np.linalg.norm(d, axis=1)


def bond_stretch(path, pairs, reference):
    """Largest ratio of a bond length in the final frame to its prepared length."""
    frame = read_final_frame(Path(path)/'frames.pdb')
    box = np.array([float(frame.cell[6:15]), float(frame.cell[15:24]), float(frame.cell[24:33])])
    xyz = np.array([[float(a[30:38]), float(a[38:46]), float(a[46:54])] for a in frame.atoms])
    if len(xyz) <= pairs.max():
        raise ValueError(f'{path}: final frame has {len(xyz)} atoms')
    return float(np.max(_lengths(xyz, box, pairs)/reference))


# ------------------------------------------------------------- observations
def segment_series(path, dt_fs, offset_ps, criteria):
    """(time, temperature, potential energy) of a validated segment, from nuclear_dyn.dat."""
    n = read_series(Path(path)/'ancillary.trunk/nuclear_dyn.dat', NUCLEAR, dt_fs)
    energy_error = float(np.max(np.abs(n['total_eV'] - n['kinetic_eV'] - n['potential_eV'])))
    if energy_error > criteria.energy_tolerance_eV:
        raise ValueError(f'{path}: total energy differs from kinetic + potential by {energy_error:.2e} eV')
    thermal, _ = stage_thermal_series(path, n)
    if thermal['status'] != 'available':
        raise ValueError(f'{path}: {thermal.get("reason")}')
    if thermal['metadata']['thermostat_type'] != 'atomic':
        raise ValueError(f'{path}: a framework run needs the atomic thermostat '
                         f'(Dynemol chose {thermal["metadata"]["thermostat_type"]})')
    if thermal['max_temperature_difference_K'] > criteria.atomic_consistency_K:
        raise ValueError(f'{path}: reported and reconstructed temperatures differ by '
                         f'{thermal["max_temperature_difference_K"]:.2f} K '
                         '(degrees of freedom of the Dynemol build and the agent disagree)')
    return offset_ps + n['time_ps'], n['temperature_K'], n['potential_eV']


class Window:
    """Trailing window of contiguous observations, screened in equal blocks."""

    def __init__(self, window_ps, criteria, target_K, atoms):
        self.window_ps, self.c, self.T, self.atoms = window_ps, criteria, target_K, atoms
        self.time = np.empty(0); self.values = np.empty((0, 2)); self.spacing = None

    def append(self, time, temperature, potential):
        t = np.asarray(time, float)
        dt = float(t[1]-t[0]) if self.spacing is None else self.spacing
        if (len(t) < 2 or not np.allclose(np.diff(t), dt, rtol=0, atol=1e-9) or
                (len(self.time) and not math.isclose(t[0]-self.time[-1], dt, abs_tol=1e-9))):
            raise ValueError('Noncontiguous or incompatible sampling grid')
        self.spacing = dt
        n = round(self.window_ps/dt)
        self.time = np.concatenate((self.time, t))[-n:]
        self.values = np.concatenate((self.values, np.column_stack((temperature, potential))))[-n:]
        return self.assess()

    def assess(self):
        c = self.c
        n = round(self.window_ps/self.spacing)
        info = dict(requested_ps=self.window_ps, available_ps=len(self.time)*self.spacing,
                    first_sample_ps=float(self.time[0]), last_sample_ps=float(self.time[-1]))
        if len(self.time) < n:
            return dict(status='insufficient_duration', checks=dict(adequate_duration=False),
                        statistics={}, details={}, window=info)
        crit = Criteria(blocks=c.blocks, tail_fraction=1.)
        stats = dict(temperature_K=block_statistics(self.time, self.values[:, 0], crit),
                     potential_eV=block_statistics(self.time, self.values[:, 1], crit))

        def drift(value, sigma, limit):
            within = abs(value) <= limit
            by_noise = (not within and c.drift_significance > 0 and abs(value) <= c.drift_significance*sigma
                        and abs(value) <= c.drift_cap_factor*limit)
            return dict(value=value, sigma=sigma, limit=limit, k=c.drift_significance,
                        ok=within or by_noise, by_noise=by_noise)
        T, E, per = stats['temperature_K'], stats['potential_eV'], self.atoms
        details = dict(
            temperature=dict(
                mean=dict(value=T['mean'], target=self.T, limit=c.temperature_error_K,
                          ok=abs(T['mean']-self.T) <= c.temperature_error_K),
                precision=dict(value=2*T['block_se'], limit=c.temperature_error_K,
                               ok=2*T['block_se'] <= c.temperature_error_K),
                drift=drift(T['drift'], T['drift_sigma'], c.temperature_drift_K)),
            potential_energy=dict(
                precision=dict(value=2*E['block_se']/per, limit=c.potential_eV_per_atom,
                               ok=2*E['block_se']/per <= c.potential_eV_per_atom),
                drift=drift(E['drift']/per, E['drift_sigma']/per, c.potential_eV_per_atom)))
        checks = dict(adequate_duration=all(s['block_ps'] >= c.min_block_ps - 1e-10 for s in stats.values()))
        checks.update({k: all(t['ok'] for t in v.values()) for k, v in details.items()})
        status = ('insufficient_duration' if not checks['adequate_duration'] else
                  'passes_screening' if all(checks.values()) else 'continue_relaxation')
        return json.loads(json.dumps(dict(status=status, checks=checks, statistics=stats,
                                          details=details, window=info)))


# --------------------------------------------------------------- reporting
NAMES = dict(temperature='T', potential_energy='E pot', adequate_duration='duration')


def failing(assessment):
    d = assessment.get('details', {})
    out_ = [f'{NAMES[k]}: {", ".join(t for t, v in tests.items() if not v["ok"])}'
            for k, tests in d.items() if not all(v['ok'] for v in tests.values())]
    return out_ or [NAMES.get(k, k) for k, v in assessment['checks'].items() if not v]


def show(name, span, assessment, atoms):
    verdict = 'PASS' if assessment['status'] == 'passes_screening' else (
        'continue (' + '; '.join(failing(assessment)) + ')')
    out()
    out(f'  {name}  |  {span}  |  {verdict}')
    d, s = assessment.get('details', {}), assessment.get('statistics', {})
    if not d:
        return
    out(f'    {"":<20}{"mean":>10} {"target":>10} {"2 SE":>8} {"drift":>9} {"2σ noise":>9} {"limit":>7}   result')
    for key, label, stat, scale, fmt in (('temperature', 'T (K)', 'temperature_K', 1., '.1f'),
                                         ('potential_energy', 'E pot (meV/atom)', 'potential_eV',
                                          1000/atoms, '.2f')):
        tests, mean = d[key], s[stat]['mean']*scale
        unit = 1. if key == 'temperature' else 1000.
        target = f'{tests["mean"]["target"]:g} ± {tests["mean"]["limit"]:g}' if 'mean' in tests else '-'
        dr = tests['drift']
        bad = [t for t, v in tests.items() if not v['ok']]
        result = ('ok' + (' (drift within noise)' if dr['by_noise'] else '')) if not bad else 'FAIL: ' + ', '.join(bad)
        out(f'    {label:<20}{mean:>10{fmt}} {target:>10} {tests["precision"]["value"]*unit:>8{fmt}} '
            f'{dr["value"]*unit:>+9{fmt}} {dr["k"]*dr["sigma"]*unit:>9{fmt}} {dr["limit"]*unit:>7g}   {result}')


# ------------------------------------------------------------------ runner
class Runner:
    """Validated NVT continuation segments in one directory, reused when resuming."""

    def __init__(self, output, history, previous, names, launcher, bonds, criteria):
        self.output, self.history, self.previous = output, history, previous
        self.names, self.launcher, self.bonds, self.c = names, launcher, bonds, criteria

    def segment(self, name, regime, offset, window):
        path = self.output/name
        record = dict(stage=name, relative_directory=name, directory=str(path), status='preparing',
                      start_time_ps=offset, duration_ps=regime.duration_ps, steps=regime.steps(),
                      dt_fs=regime.dt_fs, thermostat_ps=regime.thermostat_ps,
                      previous_directory=str(self.previous), started_at=timestamp())
        self.history.append(record)
        save_history(self.output, self.history)
        try:
            if path.exists():
                checked = check_run(path)
                if not checked.ok:
                    raise AgentError(f'{name} exists but its MD did not finish or does not validate.',
                                     stage=STAGE, where=path, details=list(checked.errors)[:5],
                                     fix=f'remove it (rm -rf {path}) and rerun; finished segments are kept.')
                record['reused'] = True
                out(f'  {name}: reusing the finished MD in {report.short(path)}')
            else:
                prep = prepare_continuation(self.previous, path, [self.previous/n for n in self.names],
                                            duration_ps=regime.duration_ps, steps=regime.steps(),
                                            updates=regime.updates(), system_kind='framework')
                if not prep.ok:
                    raise RuntimeError('; '.join(prep.errors))
                record['preparation_warnings'] = list(prep.warnings)
                update_stage(self.output, self.history, record, status='running')
                start = perf_counter()
                run(path, launcher=self.launcher)
                record['md_launcher_elapsed_s'] = perf_counter() - start
            update_stage(self.output, self.history, record, status='validating')
            checked = check_run(path)
            if not checked.ok:
                raise RuntimeError('; '.join(checked.errors))
            stretch = bond_stretch(path, *self.bonds)
            record['max_bond_stretch'] = stretch
            if stretch > self.c.bond_stretch:
                raise AgentError(f'{name}: a bond reached {stretch:.2f} x its prepared length '
                                 f'(limit {self.c.bond_stretch:g}); the framework topology broke.',
                                 stage=STAGE, where=path,
                                 fix='inspect frames.pdb; check the force field and the starting structure.')
            assessment = window.append(*segment_series(path, regime.dt_fs, offset, self.c))
            update_stage(self.output, self.history, record, status='completed', simulation_validated=True,
                         cumulative_time_ps=offset + regime.duration_ps, assessment=assessment,
                         completed_at=timestamp())
            self.previous = path
            return assessment
        except (Exception, KeyboardInterrupt) as exc:
            update_stage(self.output, self.history, record,
                         status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                         failed_phase=record['status'], error=str(exc), ended_at=timestamp())
            _dump(self.output/'failure.json', dict(stage=name, error=str(exc), ended_at=timestamp()))
            raise


# --------------------------------------------------------------- pipeline
def _manifest(root):
    from .liquid_workflow import load_preparation
    m = load_preparation(root)
    if m.get('kind') != 'framework':
        raise ValueError(f'{root} was not prepared by prepare-framework')
    return m


def relaxation_endpoint(root):
    history = json.loads((root/'relaxation/workflow_history.json').read_text())
    if len(history) != 1 or history[0]['status'] != 'completed' or not history[0].get('simulation_validated'):
        raise ValueError('Framework relaxation not completed and validated')
    return Path(history[0]['directory'])


def relax(root, launcher, settings=SolidSettings()):
    """2 ps NVT from the prepared input and its Maxwell-Boltzmann velocities."""
    from .workflow import Stage, run_workflow
    root = Path(root)
    m = _manifest(root)
    r = settings.relax
    stage = Stage('stage_01_relax', r.duration_ps, r.steps(), r.updates())
    history = run_workflow(root/'relaxation', root/'input.pdb',
                           [root/'forcefield'/n for n in m['forcefield_files']], root/'card.inpt',
                           [stage], system_kind='framework', launcher=launcher,
                           initial_velocities=root/'velocity_MM.inpt')
    stretch = bond_stretch(root/'relaxation'/stage.name, *prepared_bonds(root/'input.pdb'))
    if stretch > settings.criteria.bond_stretch:
        raise AgentError(f'Relaxation: a bond reached {stretch:.2f} x its prepared length; '
                         'the framework topology broke.', stage='relax', where=root/'relaxation',
                         fix='inspect frames.pdb; check the force field and the starting structure.')
    out(f'    largest bond stretch {stretch:.3f} x prepared length')
    return history


def thermalize(root, launcher, settings=SolidSettings()):
    """Pilot, extensions and the production check, into RUN/thermalization."""
    root = Path(root)
    m = _manifest(root)
    s = settings
    for regime in (s.pilot, s.extension, s.check):
        regime.steps()
    if s.window_ps > s.pilot.duration_ps or s.pilot.duration_ps > s.maximum_ps:
        raise ValueError('The pilot must cover the window within the budget')
    source = relaxation_endpoint(root)
    output = root/'thermalization'
    T, atoms, names = float(m['temperature_K']), int(m['atoms']), tuple(m['forcefield_files'])
    config = json.loads(json.dumps(dict(source=str(source), settings=asdict(s), target_temperature_K=T,
                                        atoms=atoms, forcefield_names=list(names))))
    if output.exists():
        if (output/'final_decision.json').exists() or not (output/'config.json').is_file():
            raise ValueError(f'{output} exists' + (' and is finished' if (output/'final_decision.json').exists()
                             else ' without config.json') + '; move it aside to thermalize again')
        if json.loads((output/'config.json').read_text()) != config:
            raise AgentError('The unfinished thermalization was started with other settings or source.',
                             stage=STAGE, where=output/'config.json',
                             fix='rerun with the same options, or move the directory aside.')
        (output/'failure.json').unlink(missing_ok=True)
        out(f'Resuming {report.short(output)}: finished segments are assessed again, not rerun.')
    else:
        output.mkdir()
        _dump(output/'config.json', config)
    history = []
    save_history(output, history)
    runner = Runner(output, history, source, names, launcher, prepared_bonds(root/'input.pdb'), s.criteria)
    c = s.criteria
    out(f'{"Segments":<12}pilot {s.pilot.duration_ps:g} ps, extensions {s.extension.duration_ps:g} ps, '
        f'budget {s.maximum_ps:g} ps; NVT, dt {s.pilot.dt_fs:g} fs, tau_T {s.pilot.thermostat_ps:g} ps')
    out(f'{"Screening":<12}window {s.window_ps:g} ps in {c.blocks} blocks; T {T:g} ± {c.temperature_error_K:g} K, '
        f'E pot {1000*c.potential_eV_per_atom:g} meV/atom; drifts within {c.drift_significance:g} sigma of noise pass')

    window = Window(s.window_ps, c, T, atoms)
    assessment = runner.segment('stage_00_pilot', s.pilot, 0., window)
    elapsed, index = s.pilot.duration_ps, 0
    show('stage_00_pilot', f'window {max(0., elapsed-s.window_ps):g}-{elapsed:g} ps', assessment, atoms)
    while assessment['status'] != 'passes_screening' and elapsed + s.extension.duration_ps <= s.maximum_ps + 1e-9:
        index += 1
        name = f'stage_{index:02d}_extension'
        assessment = runner.segment(name, s.extension, elapsed, window)
        elapsed += s.extension.duration_ps
        show(name, f'window {elapsed-s.window_ps:g}-{elapsed:g} ps', assessment, atoms)
    passed = assessment['status'] == 'passes_screening'
    result = dict(config, final_time_ps=elapsed,
                  decision=dict(action='passes_screening' if passed else 'stop_budget',
                                reason='All screening criteria satisfied' if passed else
                                f'Budget of {s.maximum_ps:g} ps used; failing: {"; ".join(failing(assessment))}'),
                  thermalized_directory=str(runner.previous), last_directory=str(runner.previous),
                  assessment=assessment, checks=[])
    if passed and s.run_check:
        offset = elapsed
        for attempt in range(1 + s.check_repeats):
            name = 'production_check' if attempt == 0 else f'production_check_{attempt+1:02d}'
            own = Window(s.check.duration_ps, c, T, atoms)
            check = runner.segment(name, s.check, offset, own)
            offset += s.check.duration_ps
            show(name, f'{offset-s.check.duration_ps:g}-{offset:g} ps, own window', check, atoms)
            entry = dict(status=check['status'], failing=failing(check) if check['status'] != 'passes_screening'
                         else [], directory=str(runner.previous), assessment=check, completed_at=timestamp())
            result['checks'].append(entry)
            if check['status'] == 'passes_screening':
                break
            if attempt < s.check_repeats:
                out('    check failed: continuing with one more 10 ps check from its end')
        result['production_check'] = result['checks'][-1]
        result['total_check_ps'] = offset - elapsed
        if result['production_check']['status'] == 'passes_screening':
            result['last_directory'] = result['production_check']['directory']
    result['completed_at'] = timestamp()
    _dump(output/'final_decision.json', result)
    rows = [('thermalization', f'PASS after {elapsed:g} ps' if passed else
             f'STOPPED at the {s.maximum_ps:g} ps budget ({"; ".join(failing(assessment))})')]
    if 'production_check' in result:
        pc = result['production_check']
        rows.append(('production check', 'PASS' if pc['status'] == 'passes_screening'
                     else 'FAIL (' + '; '.join(pc['failing']) + ')'))
    rows.append(('continue from', report.short(result['last_directory'])))
    report.result_block(rows)
    return result


def run_pipeline(root, launcher, settings=SolidSettings(), stop_after=None):
    """relax -> thermalize -> production input for a prepare-framework run; resumes."""
    from .liquid_workflow import _hand_off, _now, _elapsed
    from .production_input import write_production_input
    root = Path(root)
    _manifest(root)
    log_path = root/'pipeline.json'
    log = json.loads(log_path.read_text()) if log_path.is_file() else []
    for phase in ('relax', 'thermalize'):
        done = ((root/'relaxation/workflow_history.json').is_file() and _relaxed(root) if phase == 'relax'
                else (root/'thermalization/final_decision.json').is_file())
        if phase == 'relax' and (root/'relaxation').exists() and not done:
            raise ValueError(f'{root/"relaxation"} is unfinished; inspect it, then move it aside to rerun')
        if done:
            report.section(f'{phase}: already finished, skipping')
        else:
            entry = dict(phase=phase, started_at=_now())
            report.section(phase, entry['started_at'])
            try:
                relax(root, launcher, settings) if phase == 'relax' else thermalize(root, launcher, settings)
            except BaseException as exc:
                entry.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                             error=str(exc), ended_at=_now())
                log.append(entry); log_path.write_text(json.dumps(log, indent=2)+'\n')
                out(f'\n=== {phase} {entry["status"]} after {_elapsed(entry)}: {exc}')
                raise
            entry.update(status='completed', ended_at=_now())
            log.append(entry); log_path.write_text(json.dumps(log, indent=2)+'\n')
            out(f'\n    {phase} completed in {_elapsed(entry)}')
            if phase == 'thermalize' and not (root/'production_input').exists():
                _hand_off(root, write_production_input)
        if phase == stop_after:
            out(f'\n=== stopping after {phase} as requested')
            break
    return summary(root)


def _relaxed(root):
    try:
        relaxation_endpoint(root)
        return True
    except (OSError, ValueError, KeyError):
        return False


def summary(root):
    root = Path(root)
    s = {}
    if _relaxed(root):
        s['relax_ps'] = json.loads((root/'relaxation/workflow_history.json').read_text())[0]['duration_ps']
    decision = root/'thermalization/final_decision.json'
    rows = []
    if decision.is_file():
        d = json.loads(decision.read_text())
        s.update(thermalization_ps=d['final_time_ps'], thermalization_action=d['decision']['action'],
                 check_ps=d.get('total_check_ps', 0.))
        if d.get('production_check'):
            s['production_check'] = d['production_check']['status']
        s['last_directory'] = d['last_directory']
    production = root/'production_input/production.json'
    s['production_input'] = str(production.parent) if production.is_file() else None
    s['total_md_ps'] = sum(s.get(k) or 0. for k in ('relax_ps', 'thermalization_ps', 'check_ps'))
    parts = [f'{label} {s[k]:g} ps' for k, label in (('relax_ps', 'relax'), ('thermalization_ps', 'thermalization'),
                                                     ('check_ps', 'check')) if s.get(k)]
    rows.append(('MD time', f'{s["total_md_ps"]:g} ps' + (' = ' + ' + '.join(parts) if parts else '')))
    if decision.is_file():
        rows.append(('thermalization', 'PASS' if s['thermalization_action'] == 'passes_screening'
                     else f'not passed ({d["decision"]["reason"]})'))
        if 'production_check' in s:
            rows.append(('production check', 'PASS' if s['production_check'] == 'passes_screening' else 'FAIL'))
        rows.append(('production input', report.short(s['production_input']) if s['production_input']
                     else 'not written'))
    report.section('summary')
    for label, value in rows:
        out(f'    {label:<19}{value}')
    return s
