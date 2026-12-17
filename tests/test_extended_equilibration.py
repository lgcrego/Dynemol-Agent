"""Synthetic regression tests of metadata-aware NPT screening (no MD)."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from dynemol_agent.equilibration import assess_run
from dynemol_agent.thermal import KB_EV


def fixture(root, kind='molecular', internal=300., samples=200, frozen=False,
            atomic_offset=0.):
    root.mkdir()
    (root/'log.trunk').mkdir()
    (root/'ancillary.trunk').mkdir()
    atoms = 600
    active = atoms - 1 if frozen else atoms
    f_atomic = 3 * active
    f_temperature = 300 if kind == 'molecular' else f_atomic
    (root/'input.pdb').write_text('ATOM  \n' * atoms)
    if kind is not None:
        (root/'log.trunk/thermal_metadata.dat').write_text(
            f'thermostat_algorithm = Berendsen\nthermostat_type = {kind}\n'
            f'temperature_dof = {f_temperature}\natomic_dof = {f_atomic}\n'
            f'active_atoms = {active}\nactive_molecules = 100\n')
    steps = np.arange(1, samples + 1) * 1000
    T = np.full(samples, 300.)
    if kind == 'molecular':
        E = .5 * KB_EV * (f_temperature*T + (f_atomic-f_temperature)*internal)
    else:
        E = .5 * KB_EV * f_atomic * (T + atomic_offset)
    E = np.round(E, 5)
    U = np.full(samples, -50.)
    np.savetxt(root/'ancillary.trunk/nuclear_dyn.dat', np.column_stack((steps,T,E,U,E+U)), fmt=['%d']+['%.5f']*4)
    np.savetxt(root/'ancillary.trunk/thermodynamics.dat', np.column_stack((steps,T,np.full(samples,.74),np.ones(samples),E+U)), fmt=['%d']+['%.5f']*4)
    (root/'log.trunk/MM_log.out').write_text(f'time : {steps[-1]*.2/1000:.5f} ps\nPotential Energy (gmx-like) : -50.0\n')
    return int(steps[-1])


def main():
    cases = [
        ('molecular_equilibrated', {}, 'passes_screening'),
        ('hot_internal', {'internal':500.}, 'continue_relaxation'),
        ('atomic_equilibrated', {'kind':'atomic'}, 'passes_screening'),
        ('atomic_inconsistent', {'kind':'atomic','atomic_offset':10.}, 'failed_validation'),
        ('legacy', {'kind':None}, 'thermal_description_unavailable'),
        ('frozen', {'frozen':True}, 'thermal_description_unavailable'),
        ('short', {'samples':10}, 'insufficient_duration'),
    ]
    with TemporaryDirectory() as tmp:
        for name, options, expected in cases:
            root = Path(tmp)/name
            steps = fixture(root, **options)
            r = assess_run(root, .2, steps, 100)
            assert r['status'] == expected, (name, r)
            if name == 'hot_internal':
                assert r['checks']['temperature'] and not r['checks']['internal_temperature']
            if name == 'legacy':
                legacy = assess_run(root, .2, steps, 100, allow_legacy=True)
                assert legacy['status'] == 'passes_legacy_screening'
            if name == 'frozen':
                strict = assess_run(root, .2, steps, 100, allow_legacy=True)
                assert strict['status'] == 'thermal_description_unavailable'
            print(f'{name}: PASS ({expected})')
    print('All extended equilibration tests passed.')


if __name__ == '__main__':
    main()
