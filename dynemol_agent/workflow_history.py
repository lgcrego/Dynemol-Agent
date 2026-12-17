"""Persistent history of Dynemol simulation workflows."""
import json
from pathlib import Path
from datetime import datetime, timezone


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def save_history(workdir, history):
    output = Path(workdir) / 'workflow_history.json'
    temporary = output.with_suffix('.json.tmp')
    with temporary.open('w') as stream:
        json.dump(history, stream, indent=4, allow_nan=False)
        stream.write('\n')
    temporary.replace(output)
    return output


def load_history(workdir):
    with (Path(workdir) / 'workflow_history.json').open() as stream:
        return json.load(stream)


def update_stage(workdir, history, record, **changes):
    record.update(changes)
    record['updated_at'] = timestamp()
    return save_history(workdir, history)
