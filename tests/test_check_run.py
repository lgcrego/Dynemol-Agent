"""Inspect an existing Dynemol simulation without changing it."""
import argparse
from pathlib import Path
from dynemol_agent.run_validation import check_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workdir', type=Path)
    parser.add_argument("--manual", action="store_true")
    args = parser.parse_args()
    result = check_run(args.workdir, managed=not args.manual)
    print(f'Integration steps: {result.last_step} / {result.expected_steps}')
    print(f'Final frame time: {result.final_time_ps} ps')
    for message in result.errors:
        print('ERROR:', message)
    for message in result.warnings:
        print('WARNING:', message)
    print('PASS' if result.ok else 'FAIL')
    return 0 if result.ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
