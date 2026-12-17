"""Print an equilibration assessment for a completed simulation stage."""
import argparse
from dynemol_agent.equilibration import assess_run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('workdir')
    p.add_argument('--dt-fs', type=float, required=True)
    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--molecules', type=int, required=True)
    p.add_argument('--temperature', type=float, default=300.)
    p.add_argument('--pressure', type=float, default=1.)
    a = p.parse_args()
    r = assess_run(a.workdir, a.dt_fs, a.steps, a.molecules,
                   target_temperature=a.temperature, target_pressure=a.pressure)
    print('Status:', r['status'])
    for key, passed in r['checks'].items():
        print(f'{key:22s}: {"PASS" if passed else "NOT PASSED"}')
    print('\nTail block statistics:')
    for key, s in r['statistics'].items():
        print(f'{key:22s}: mean={s["mean"]:.6g}  '
              f'drift={s["drift"]:+.6g}  block_SE={s["block_se"]:.6g}  '
              f'block_ps={s["block_ps"]:.6g}')


if __name__ == '__main__':
    main()
