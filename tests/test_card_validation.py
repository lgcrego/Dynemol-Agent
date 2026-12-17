"""Run preflight against a prepared directory; no Dynemol execution."""
import argparse
from pathlib import Path
from dynemol_agent.card_validation import validate_card


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workdir', type=Path)
    parser.add_argument('--system-kind', choices=('isolated','periodic'))
    args=parser.parse_args()
    result=validate_card(args.workdir/'card.inpt', args.workdir/'input.pdb', system_kind=args.system_kind)
    print(f'Integration time step: {result.dt_fs} fs')
    for message in result.errors:
        print('ERROR:',message)
    for message in result.warnings:
        print('WARNING:',message)
    print('PASS' if result.ok else 'FAIL')
    return 0 if result.ok else 1


if __name__=='__main__':
    raise SystemExit(main())
