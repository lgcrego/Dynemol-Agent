"""Prepare independent ACN reference runs; never launch MD or overwrite inputs."""
import argparse
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from tools.continuation import prepare_continuation, _read_card, _real
from tools.run_validation import check_run

NAMES = ('A_NVE', 'B_NVT_all_atomic', 'D_NPT_all_atomic')


def ensemble_card(text, name):
    if name not in NAMES:
        raise ValueError(name)
    lines = []
    for line in text.splitlines():
        key = line.split('!', 1)[0].split('=', 1)[0].strip().lower()
        if name != NAMES[2] and key in ('pressure', 'pressure_relaxation_time'):
            continue
        if name == NAMES[0] and key == 'thermostat':
            line = 'thermostat = Microcanonical'
        lines.append(line)
    return '\n'.join(lines)+'\n'


def prepare(source, output, duration):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or source in output.parents:
        raise ValueError('Choose a new output directory outside the seed run')
    card = _read_card(source/'card.inpt')
    expected = {'thermostat':'Berendsen', 'n_of_molecules':'100',
                'read_velocities':'true', 'mm_log_step':'100', 'mm_frame_step':'1000'}
    for k,v in expected.items():
        if card.get(k) != v:
            raise ValueError(f'Unexpected seed setting {k}: {card.get(k)}')
    for k,v in {'temperature':300.,'pressure':1.,'thermal_relaxation_time':.1,
                'pressure_relaxation_time':.05,'cutoff_radius':10.,'damping_wolf':.25}.items():
        if abs(_real(card[k])-v)>1e-9:
            raise ValueError(f'Unexpected seed setting {k}')
    dt = 1000*(_real(card['t_f'])-_real(card.get('t_i','0')))/int(card['n_t'])
    if abs(dt-.2)>1e-9:
        raise ValueError('Expected 0.2 fs seed time step')
    steps = round(duration*1000/dt)
    if steps <= 0 or abs(steps*dt/1000-duration)>1e-9 or steps%1000:
        raise ValueError('Duration must be a positive multiple of 0.2 ps')
    validation = check_run(source)
    if not validation.ok:
        raise RuntimeError('Seed validation: '+'; '.join(validation.errors))
    # Validate a conventional NPT continuation before making ensemble-specific cards.
    # Avoid requiring the existing NPT-oriented validator to support Microcanonical.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.thermostat-study-') as temp:
        root = Path(temp)/'study'
        root.mkdir()
        common = root/NAMES[2]
        result = prepare_continuation(source, common, [source/'input.prm',source/'ACN.psf'],
                                      duration_ps=duration, steps=steps, system_kind='periodic')
        if not result.ok:
            raise RuntimeError('; '.join(result.errors))
        for name in NAMES[:2]:
            dest = root/name
            shutil.copytree(common,dest)
            (dest/'card.inpt').write_text(ensemble_card((common/'card.inpt').read_text(),name))
        for name in NAMES:
            for f in ('input.pdb','velocity_MM.inpt','input.prm','ACN.psf'):
                if (root/name/f).read_bytes() != (common/f).read_bytes():
                    raise RuntimeError(f'Nonidentical restart: {name}/{f}')
        if output.exists():
            raise FileExistsError(output)
        root.rename(output)
    for name in NAMES:
        print(f'Prepared {output/name}: {duration:g} ps, {steps} steps')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='simulations/test26/stage_05_equil_A')
    p.add_argument('--output',required=True)
    p.add_argument('--duration',type=float,default=200.)
    a=p.parse_args()
    prepare(a.source,a.output,a.duration)
