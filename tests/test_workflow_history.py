
"""Test persistent workflow history."""

from pathlib import Path
from dynemol_agent.workflow_history import (
    save_history,
    load_history,
    timestamp
)


def main():

    workdir = Path("simulations/test20")
    workdir.mkdir(parents=True, exist_ok=False)

    history = [
        {
            "stage": "stage_01_quench",
            "status": "completed",
            "duration_ps": 0.01,
            "steps": 1000,
            "dt_fs": 0.01,
            "cumulative_time_ps": 0.01,
            "completed_at": timestamp()
        },
        {
            "stage": "stage_02_relaxation",
            "status": "completed",
            "duration_ps": 1.0,
            "steps": 20000,
            "dt_fs": 0.05,
            "cumulative_time_ps": 1.01,
            "completed_at": timestamp()
        }
    ]

    filename = save_history(workdir, history)

    recovered = load_history(workdir)

    assert recovered == history

    print(f"History saved: {filename}")
    print(f"Records recovered: {len(recovered)}")
    print("PASS")


if __name__ == "__main__":
    main()

