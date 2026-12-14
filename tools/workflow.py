"""Sequential molecular dynamics workflows for Dynemol."""
from dataclasses import dataclass, field
from pathlib import Path
from math import isfinite

from .dynemol import prepare_run, run
from .continuation import prepare_continuation
from .run_validation import check_run
from .analysis import summarize_stage
from .workflow_history import save_history, update_stage, timestamp


@dataclass
class Stage:
    name: str
    duration_ps: float
    steps: int
    updates: dict = field(default_factory=dict)

    @property
    def dt_fs(self):
        return 1000.0 * self.duration_ps / self.steps


def print_thermal_summary(analysis):
    """Report thermostat (COM) and internal temperatures at the end of a stage."""
    stats = analysis.get('series', {}).get('nuclear', {}).get('statistics', {})
    parts = []
    for key, label in (('temperature_com_K', 'COM'), ('temperature_internal_K', 'internal'),
                       ('temperature_atomic_K', 'atomic')):
        s = stats.get(key)
        if s:
            mean = s.get('mean')
            parts.append(f'{label} {s["last"]:.1f} K (final)' + (f', {mean:.1f} K (tail mean)' if mean is not None else ''))
    if parts:
        print('Temperatures: ' + '; '.join(parts))


def run_workflow(workdir, structure, forcefield_files, card_template, protocol,
                 *, system_kind=None, launcher='~/bin/run-SN.sh', initial_velocities=None):
    """Execute a predefined sequence of MD stages, saving status changes.

    `initial_velocities`: optional velocity_MM.inpt for the first stage (read_velocities=true).
    """
    workdir = Path(workdir).resolve()
    forcefield_files = [Path(f).resolve() for f in forcefield_files]
    protocol = list(protocol)
    if not protocol:
        raise ValueError('Empty simulation protocol')
    names = set()
    for stage in protocol:
        if (not isinstance(stage.steps, int) or isinstance(stage.steps, bool)
                or stage.steps <= 0 or not isfinite(stage.duration_ps)
                or stage.duration_ps <= 0):
            raise ValueError(f'Invalid timing: {stage.name}')
        if (not stage.name or Path(stage.name).name != stage.name
                or stage.name in ('.', '..') or stage.name in names):
            raise ValueError(f'Invalid stage name: {stage.name}')
        names.add(stage.name)
    history = []
    offset = 0.0
    for stage in protocol:
        history.append({'stage': stage.name, 'status': 'pending',
                        'duration_ps': stage.duration_ps, 'steps': stage.steps,
                        'dt_fs': stage.dt_fs, 'start_time_ps': offset,
                        'planned_end_time_ps': offset + stage.duration_ps,
                        'directory': str(workdir / stage.name),
                        'relative_directory': stage.name,
                        'updates': dict(stage.updates)})
        offset += stage.duration_ps
    workdir.mkdir(parents=True, exist_ok=False)
    save_history(workdir, history)
    previous = None
    cumulative_time = 0.0
    for stage, record in zip(protocol, history):
        directory = workdir / stage.name
        print(f'\n{"=" * 60}\nStage: {stage.name}')
        print(f'Duration: {stage.duration_ps} ps\nIntegration steps: {stage.steps}')
        print(f'Time step: {stage.dt_fs} fs')
        try:
            update_stage(workdir, history, record, status='preparing', started_at=timestamp())
            if previous is None:
                updates = dict(stage.updates)
                updates.update(t_i='0.d0', t_f=stage.duration_ps, n_t=stage.steps,
                               read_velocities=initial_velocities is not None)
                preparation = prepare_run(workdir=directory, structure=structure,
                    forcefield_files=forcefield_files, card_template=card_template,
                    updates=updates, system_kind=system_kind, velocities=initial_velocities)
                if initial_velocities is not None:
                    record['initial_velocities'] = str(initial_velocities)
            else:
                preparation = prepare_continuation(previous=previous, workdir=directory,
                    forcefield_files=[previous / f.name for f in forcefield_files],
                    duration_ps=stage.duration_ps, steps=stage.steps,
                    updates=stage.updates, system_kind=system_kind)
            record['preparation_warnings'] = list(preparation.warnings)
            for message in preparation.warnings:
                print('WARNING:', message)
            if not preparation.ok:
                raise RuntimeError('; '.join(preparation.errors))
            record['effective_card'] = (directory / 'card.inpt').read_text()
            print('Input preparation: PASS')
            update_stage(workdir, history, record, status='running')
            run(directory, launcher=launcher)
            update_stage(workdir, history, record, status='validating')
            result = check_run(directory)
            record['execution_warnings'] = list(result.warnings)
            record['execution_errors'] = list(result.errors)
            for message in result.warnings:
                print('WARNING:', message)
            if not result.ok:
                raise RuntimeError('; '.join(result.errors))
            print('Execution validation: PASS')
            cumulative_time += stage.duration_ps
            update_stage(workdir, history, record, status='analyzing',
                         simulation_validated=True, cumulative_time_ps=cumulative_time)
            analysis = summarize_stage(directory, stage.dt_fs, system_kind=system_kind)
            for message in analysis['warnings']:
                print('WARNING:', message)
            print_thermal_summary(analysis)
            update_stage(workdir, history, record, status='completed',
                         analysis=analysis, completed_at=timestamp())
            print(f'Cumulative time: {cumulative_time:.6g} ps')
            previous = directory
        except (Exception, KeyboardInterrupt) as exc:
            phase = record['status']
            status = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
            try:
                update_stage(workdir, history, record, status=status,
                             failed_phase=phase, error_type=type(exc).__name__,
                             error=str(exc), ended_at=timestamp())
            except Exception as history_error:
                print(f'WARNING: Could not save failure record: {history_error}')
            raise
    print(f'\n{"=" * 60}\nWorkflow completed successfully.')
    return history
