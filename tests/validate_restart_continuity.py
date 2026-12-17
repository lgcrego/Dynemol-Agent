"""Controlled 10 ps NPT comparison using the Test 34 restart interface.
Run from the repository root. No production modules are changed.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from dynemol_agent.continuation import prepare_continuation, _read_card, _real
from dynemol_agent.dynemol import (prepare_run, run, COORDS_INPUT, COORDS_OUTPUT,
                           agent_input_mode, inspect_coordinate_restart,
                           requires_coordinate_restart)
from dynemol_agent.run_validation import check_run
from dynemol_agent.analysis import read_series, read_mm_log, NUCLEAR, THERMO
from dynemol_agent.thermal import read_thermal_metadata, calculate_kinetic_temperatures

DT_FS = .2
HALF = 25000
LOG_STEP = 10
FRAME_STEP = 1000
CHANGES = dict(thermostat='Berendsen', temperature=300., pressure=1.,
               thermal_relaxation_time=.1, pressure_relaxation_time=.05,
               mm_log_step=LOG_STEP, mm_frame_step=FRAME_STEP)


def checked(path):
    result = check_run(path)
    for w in result.warnings:
        print('WARNING:', w, flush=True)
    if not result.ok:
        raise RuntimeError(f'{path}: ' + '; '.join(result.errors))


def launch(path, launcher, mode):
    if agent_input_mode(path) != mode:
        raise RuntimeError(f'Unexpected restart mode: {path}')
    print('Executing', path, 'input mode:', mode, flush=True)
    run(path, launcher=launcher)
    checked(path)
    print('PASS:', path.name, flush=True)


def prepare(source, target, names, steps):
    result = prepare_continuation(source, target, [source/n for n in names],
                                  duration_ps=steps*DT_FS/1000, steps=steps,
                                  updates=CHANGES, system_kind='periodic')
    for w in result.warnings:
        print('WARNING:', w, flush=True)


def verify_same_inputs(a, b, names, same_timing=False):
    for name in ['input.pdb', 'velocity_MM.inpt', *names]:
        if (a/name).read_bytes() != (b/name).read_bytes():
            raise ValueError(f'Branch inputs differ: {name}')
    ca, cb = _read_card(a/'card.inpt'), _read_card(b/'card.inpt')
    if not same_timing:
        for key in ('t_f', 'n_t'):
            ca.pop(key); cb.pop(key)
    if ca != cb:
        raise ValueError('Branch cards differ beyond permitted duration changes')


def load(path, steps):
    n = read_series(path/'ancillary.trunk/nuclear_dyn.dat', NUCLEAR, DT_FS)
    t = read_series(path/'ancillary.trunk/thermodynamics.dat', THERMO, DT_FS)
    expected = np.arange(LOG_STEP, steps+1, LOG_STEP)
    if not (np.array_equal(n['step'], t['step']) and
            np.array_equal(n['step'], expected)):
        raise ValueError(f'Unexpected ancillary sampling grid: {path}')
    data = {**n, 'density_g_cm3': t['density_g_cm3'], 'pressure_atm': t['pressure_atm']}
    m = read_thermal_metadata(path)
    if (m is None or m.thermostat_algorithm.lower() != 'berendsen' or
            m.thermostat_type != 'molecular' or m.active_atoms != 600 or
            m.active_molecules != 100 or m.atomic_dof != 1800 or m.temperature_dof != 300):
        raise ValueError(f'Expected fully active molecular Berendsen ACN metadata: {path}')
    derived = calculate_kinetic_temperatures(n['temperature_K'], n['kinetic_eV'], m,
                                              kinetic_energy_active_only=True)
    # Retain derived temperatures and kinetic energy components under native keys.
    data.update(derived)
    return data


def differences(a, b, mask):
    result = {}
    for key in a:
        if key in ('step', 'time_ps'):
            continue
        d = np.asarray(b[key])[mask] - np.asarray(a[key])[mask]
        result[key] = dict(first=float(d[0]), mean=float(d.mean()),
                           rms=float(np.sqrt(np.mean(d*d))), max_abs=float(np.max(np.abs(d))))
    return result


def write_csv(path, data):
    with path.open('x', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(data.keys())
        w.writerows(zip(*data.values()))


def initial_log(path):
    return read_mm_log(path/'log.trunk/MM_log.out')


def analyze(root):
    a, s, b, c = [root/n for n in ('A_continuous', 'shared_5ps', 'B_pdb', 'C_binary')]
    A, S, B, C = load(a, 2*HALF), load(s, HALF), load(b, HALF), load(c, HALF)
    early = A['step'] <= HALF
    pre = {k:v[early] for k,v in A.items()}
    ref = {k:v[~early] for k,v in A.items()}
    # Branch times start at zero; use integer steps, not float matching.
    if not np.array_equal(ref['step'], B['step']+HALF) or not np.array_equal(B['step'], C['step']):
        raise ValueError('Post-restart grids differ')
    all_pre = np.ones(len(S['step']), dtype=bool)
    report = {'settings': {'dt_fs': DT_FS, 'log_step': LOG_STEP, 'frame_step': FRAME_STEP,
                           'restart_ps': 5., 'total_ps': 10.},
              'pre_restart_shared_minus_continuous': differences(pre,S,all_pre),
              'post_restart': {}, 'boundary_mm_log': {}}
    for limit in (.01,.05,.1,.5,1.,5.):
        mask = B['step']*DT_FS/1000 <= limit+1e-12
        report['post_restart'][str(limit)] = {
            'pdb_minus_continuous': differences(ref,B,mask),
            'binary_minus_continuous': differences(ref,C,mask),
            'pdb_minus_binary': differences(C,B,mask)}
    logs = [initial_log(p) for p in (a,s,b,c)]
    ia = np.flatnonzero(np.isclose(logs[0]['time_ps'],5.,rtol=0,atol=1e-8))
    if len(ia)!=1 or abs(logs[1]['time_ps'][-1]-5.)>1e-8 or any(abs(l['time_ps'][0])>1e-8 for l in logs[2:]):
        raise ValueError('Expected MM energy records at boundary and restart time zero')
    for key in logs[1]:
        if key=='time_ps': continue
        av, sv, bv, cv = (float(logs[0][key][ia[0]]),float(logs[1][key][-1]),
                          float(logs[2][key][0]),float(logs[3][key][0]))
        report['boundary_mm_log'][key] = dict(continuous_5ps=av,shared_5ps=sv,
            pdb_0ps=bv,binary_0ps=cv,pdb_minus_shared=bv-sv,
            binary_minus_shared=cv-sv,pdb_minus_binary=bv-cv)
    report['boundary_note'] = ('Native MM_log units; component energies labeled kJ/mol, '
        'gmx-like potential retained in native units. Final and initial evaluations may '
        'differ in force/coupling order; PDB minus binary compares matched initializations. '
        'No time-zero kinetic or pressure sample assumed.')
    for name, data, offset in [('A',A,0),('shared',S,0),('B',B,HALF),('C',C,HALF)]:
        export = dict(data)
        export['step'] = data['step']+offset
        export['time_ps'] = export['step']*DT_FS/1000
        write_csv(root/f'{name}_timeseries.csv',export)
    with (root/'continuity_report.json').open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    key='Potential Energy (gmx-like)'
    print('Boundary potential (native MM_log units):',report['boundary_mm_log'][key],flush=True)
    for window in ('0.01','0.1','5.0'):
        d=report['post_restart'][window]
        print(f'First {window} ps: potential RMS difference (eV): PDB={d["pdb_minus_continuous"]["potential_eV"]["rms"]:.8g}, binary={d["binary_minus_continuous"]["potential_eV"]["rms"]:.8g}',flush=True)
    print('Report:',root/'continuity_report.json',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--restart-from',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--forcefield',nargs='+',default=['input.prm','ACN.psf'])
    p.add_argument('--launcher',default=None)
    args=p.parse_args()
    source=args.restart_from.expanduser().resolve(strict=True)
    root=args.output.expanduser().resolve()
    if root.exists() or source in root.parents:
        raise ValueError('Use a new output directory outside the source')
    if requires_coordinate_restart(source):
        raise ValueError('Use the original legacy Test 26 source for matched initial conditions')
    if any(Path(n).name != n for n in args.forcefield):
        raise ValueError('Force-field arguments must be basenames')
    checked(source)
    a,s,b,c=[root/n for n in ('A_continuous','shared_5ps','B_pdb','C_binary')]
    prepare(source,a,args.forcefield,2*HALF)
    prepare(source,s,args.forcefield,HALF)
    verify_same_inputs(a,s,args.forcefield)
    launch(a,args.launcher,'pdb')
    launch(s,args.launcher,'pdb')
    prepare(s,c,args.forcefield,HALF)
    # Explicit experimental PDB control: prepare from the exact same formatted
    # structure, velocity and card as C, without a binary input. Never delete
    # a checkpoint or change production continuation fallback rules.
    prepare_run(b,c/'input.pdb',[c/n for n in args.forcefield],c/'card.inpt',
                velocities=c/'velocity_MM.inpt',system_kind='periodic')
    verify_same_inputs(b,c,args.forcefield,same_timing=True)
    if (s/COORDS_OUTPUT).read_bytes() != (c/COORDS_INPUT).read_bytes():
        raise ValueError('Binary restart transfer differs')
    print('Matched branch inputs and binary transfer: PASS',flush=True)
    launch(b,args.launcher,'pdb')
    launch(c,args.launcher,'binary')
    analyze(root)
    print('PASS: execution and comparison completed (not a physical pass criterion)',flush=True)


if __name__=='__main__':
    main()
