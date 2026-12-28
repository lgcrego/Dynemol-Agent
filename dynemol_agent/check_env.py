"""`dynemol-agent check-env`: what this installation can run, and what is missing."""
import importlib
import os
import shutil

from .dynemol import LAUNCHER_ENV

PYTHON = [('numpy', 'all'), ('scipy', 'all'), ('matplotlib', 'figures'),
          ('rdkit', 'Mode 1; Mode 2 species built from a PSF'), ('parmed', 'Mode 1, prepare-framework')]
PROGRAMS = [('packmol', 'packing (Mode 1; Mode 2 without --structure)'),
            ('antechamber', 'Mode 1, prepare-framework (AmberTools)'),
            ('parmchk2', 'Mode 1, prepare-framework (AmberTools)'),
            ('am1bcc', 'prepare-framework (AmberTools)'),
            ('atomtype', 'prepare-framework (AmberTools)'),
            ('tleap', 'Mode 1, prepare-framework (AmberTools)')]


def check_environment(launcher=None, out=print):
    """Print one line per dependency; return the number of missing items."""
    from . import __version__
    missing = 0
    out(f'Dynemol-Agent {__version__}')
    out('  Python packages')
    for name, use in PYTHON:
        try:
            module = importlib.import_module(name)
            out(f'    ok       {name:<12s}{getattr(module, "__version__", "")}')
        except ImportError:
            missing += 1
            out(f'    MISSING  {name:<12s}needed for {use}')
    out('  Programs on PATH')
    for name, use in PROGRAMS:
        path = shutil.which(name)
        if path:
            out(f'    ok       {name:<12s}{path}')
        else:
            missing += 1
            out(f'    MISSING  {name:<12s}needed for {use}')
    out('  Dynemol launcher')
    value = launcher or os.environ.get(LAUNCHER_ENV)
    source = '--launcher' if launcher else f'${LAUNCHER_ENV}'
    if not value:
        missing += 1
        out(f'    MISSING  give --launcher PATH or export {LAUNCHER_ENV}=PATH '
            '(template: examples/launcher/run-dynemol.sh)')
    elif not os.path.isfile(os.path.expanduser(value)):
        missing += 1
        out(f'    MISSING  {value} ({source}) is not a file')
    else:
        out(f'    ok       {os.path.expanduser(value)} ({source})')
    if os.environ.get('PYTHONPATH'):
        out(f'  note: PYTHONPATH is set ({os.environ["PYTHONPATH"]}); AmberTools\' bundled Python '
            'packages can shadow the virtual environment (unset PYTHONPATH).')
    out(f'  {"everything found" if not missing else f"{missing} item(s) missing"}')
    return missing
