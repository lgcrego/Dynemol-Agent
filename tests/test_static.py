"""Static checks of the package source (no execution)."""
import ast
from pathlib import Path
import unittest

PACKAGE = Path(__file__).resolve().parents[1]/'dynemol_agent'


class NoShadowedModules(unittest.TestCase):
    """A function must not assign a name that the module imports at top level.

    Python then treats the name as local in the whole function, and every use of the
    module there fails (UnboundLocalError) - e.g. `report = ...` next to report.preparation().
    """
    def test_no_function_shadows_a_module_import(self):
        problems = []
        for path in sorted(PACKAGE.glob('*.py')):
            tree = ast.parse(path.read_text())
            imported = {a.asname or a.name.split('.')[0] for n in tree.body
                        if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
            for fn in ast.walk(tree):
                if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                assigned = {n.id for n in ast.walk(fn)
                            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
                for name in sorted(assigned & imported):
                    problems.append(f'{path.name}:{fn.lineno} {fn.name}() assigns {name!r}')
        self.assertEqual(problems, [])


if __name__ == '__main__':
    unittest.main()
