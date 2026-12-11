"""Replay all available pilot/adaptive histories in a simulation directory tree."""
import argparse
import json
from pathlib import Path
from .replay_relaxation import replay
from .relaxation_analysis import Settings


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_dir',type=Path)
    parser.add_argument('--output',type=Path,default=Path('replay_results.json'))
    parser.add_argument('--target',type=float,default=300.)
    args=parser.parse_args()
    groups={}
    for path in sorted(args.source_dir.rglob('workflow_history.json')):
        if path.parent.name not in ('pilot','adaptive'): continue
        regime = path.parent.parent
        if 'thermalization' not in path.parts and not (regime.name in ('standard','fine') and regime.parent.name.startswith('test')): continue
        groups.setdefault(path.parent.parent,[]).append(path)
    if not groups: parser.error('No pilot/adaptive thermalization histories found')
    results={}
    for regime,paths in sorted(groups.items()):
        records=sum([json.loads(p.read_text()) for p in paths],[])
        if len({r['start_time_ps'] for r in records})!=len(records):
            raise ValueError(f'Overlapping stage records in {regime}')
        rows=replay(records,Settings(target=args.target))
        results[str(regime)]={'sources':[str(p) for p in paths],'results':rows}
        print(regime,[(r['time_ps'],r['blocks'],r['classification'],r['tau_ps']) for r in rows])
    args.output.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
