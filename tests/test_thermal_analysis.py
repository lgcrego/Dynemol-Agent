"""Integration test using previously completed Dynemol stages."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

from dynemol_agent.analysis import summarize_stage


def main():
    molecular = Path('simulations/test24/stage_01')
    atomic = Path('simulations/test25/stage_01')
    for directory, dt, kind, mode in (
        (molecular, 0.01, 'periodic', 'molecular'),
        (atomic, 0.1, 'isolated', 'atomic'),
    ):
        report = summarize_stage(directory, dt, system_kind=kind)
        thermal = report['thermal']
        assert thermal['status'] == 'available', thermal
        assert thermal['metadata']['thermostat_type'] == mode
        stats = report['series']['nuclear']['statistics']
        assert 'temperature_atomic_K' in stats
        if mode == 'molecular':
            assert 'temperature_com_K' in stats
            assert 'temperature_internal_K' in stats
        else:
            assert 'temperature_internal_K' not in stats
            assert thermal['max_temperature_difference_K'] < 0.1
        json.dumps(report, allow_nan=False)
        print(directory, 'PASS')
        for key, value in stats.items():
            if key.startswith('temperature'):
                print(f'  {key}: tail mean={value.get("mean")} K, final={value["last"]:.5f} K')

    report = summarize_stage('simulations/test22/stage_01_quench',
                             0.01, system_kind='periodic')
    assert report['thermal']['status'] == 'unavailable'
    assert 'temperature_atomic_K' not in report['series']['nuclear']['statistics']
    print('Legacy stage without metadata: PASS')

    # Exercise the safety guard without modifying the original simulation.
    with TemporaryDirectory() as temp:
        root = Path(temp)
        for rel in ('input.pdb', 'log.trunk/thermal_metadata.dat',
                    'ancillary.trunk/nuclear_dyn.dat'):
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(molecular / rel, dest)
        path = root / 'log.trunk/thermal_metadata.dat'
        text = path.read_text()
        assert 'active_atoms = 600' in text and 'atomic_dof = 1800' in text
        path.write_text(text.replace('active_atoms = 600', 'active_atoms = 599')
                            .replace('atomic_dof = 1800', 'atomic_dof = 1797'))
        report = summarize_stage(root, 0.01, system_kind='periodic')
        assert report['thermal']['status'] == 'unavailable'
        assert 'DYN-007' in report['thermal']['reason']
        assert 'temperature_atomic_K' not in report['series']['nuclear']['statistics']
        print('Unverified active kinetic energy: PASS')
    print('All thermal analysis integration tests passed.')


if __name__ == '__main__':
    main()
