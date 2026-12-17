"""Analyze a real Dynemol run from the project root."""
import argparse
from dynemol_agent.analysis import analyze_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('workdir')
    parser.add_argument('--dt-fs', type=float, required=True)
    parser.add_argument('--steps', type=int, required=True)
    args = parser.parse_args()
    result = analyze_run(args.workdir, args.dt_fs, args.steps)
    for key, value in result.items():
        if key != 'statistics':
            print(f'{key}: {value}')
    print('\nStatistics over final half of run:')
    for key, s in result['statistics'].items():
        print(f"{key:18s} mean={s['mean']:12.6f}  SD={s['std']:12.6f}  "
              f"slope/ps={s['slope_per_ps']:+.6g}")
        print('  block means:', ', '.join(f'{v:.6f}' for _, v in s['blocks']))
    if not (result['reached_final_output'] and result['energy_consistent']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
