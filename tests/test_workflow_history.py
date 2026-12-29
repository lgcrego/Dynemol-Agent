"""Persistent workflow history: save and reload."""
from dynemol_agent.workflow_history import save_history, load_history, timestamp


def test_history_round_trip(tmp_path):
    history = [
        {'stage': 'stage_01_quench', 'status': 'completed', 'duration_ps': 0.01, 'steps': 1000,
         'dt_fs': 0.01, 'cumulative_time_ps': 0.01, 'completed_at': timestamp()},
        {'stage': 'stage_02_relaxation', 'status': 'completed', 'duration_ps': 1.0, 'steps': 20000,
         'dt_fs': 0.05, 'cumulative_time_ps': 1.01, 'completed_at': timestamp()},
    ]
    save_history(tmp_path, history)
    assert load_history(tmp_path) == history
