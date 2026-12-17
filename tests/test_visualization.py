"""Regression test using existing Dynemol simulations, no MD execution."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import numpy as np
from dynemol_agent.visualization import collect_stages, generate_figures


def main():
    for name in ('test22', 'test24', 'test25'):
        source = Path('simulations') / name
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / name
            root.mkdir()
            history = json.loads((source / 'workflow_history.json').read_text())
            for record in history:
                if record['status'] != 'completed':
                    continue
                relative = record.get('relative_directory', record['stage'])
                old, new = source / relative, root / relative
                new.mkdir(parents=True)
                for filename in ('input.pdb', 'card.inpt', 'ancillary.trunk/nuclear_dyn.dat',
                                 'ancillary.trunk/thermodynamics.dat', 'log.trunk/thermal_metadata.dat'):
                    if (old / filename).is_file():
                        (new / filename).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(old / filename, new / filename)
            (root / 'workflow_history.json').write_text(json.dumps(history))
            stages = collect_stages(root)
            for stage in stages:
                for time, values in stage['series'].values():
                    assert len(time) == len(values)
                    assert np.all(time >= stage['start'] - 1e-9)
                    assert np.all(time <= stage['end'] + 1e-9)
            files = generate_figures(root, dpi=100)
            names = {p.stem for p in files}
            assert {'temperature', 'kinetic_energy', 'potential_energy', 'total_energy'} <= names
            if name == 'test22':
                assert len(stages) == 3
                assert np.isclose(stages[-1]['end'], 2.01)
                assert {'pressure', 'density'} <= names
                assert 'kinetic_components' not in names
            elif name == 'test24':
                assert {'kinetic_components', 'temperature_log', 'density', 'pressure'} <= names
                assert 'temperature_internal_K' in stages[0]['series']
            else:
                assert 'temperature_atomic_K' in stages[0]['series']
                assert 'kinetic_components' not in names
                assert 'pressure' not in names
            assert all(p.stat().st_size > 0 for p in files)
            print(f'{name}: PASS ({len(files)} figures)')


if __name__ == '__main__':
    main()
