"""dynemol-agent check-env: reports packages, programs and the launcher."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dynemol_agent.check_env import check_environment


class CheckEnv(unittest.TestCase):
    def run_check(self, launcher=None, env=None, which=lambda name: f'/usr/bin/{name}'):
        lines = []
        with patch.dict('os.environ', env or {}, clear=True), \
             patch('shutil.which', side_effect=which), \
             patch('importlib.import_module', side_effect=lambda name: type('M', (), {'__version__': '1'})):
            missing = check_environment(launcher, out=lines.append)
        return missing, '\n'.join(lines)

    def test_everything_found(self):
        with TemporaryDirectory() as tmp:
            launcher = Path(tmp)/'run.sh'; launcher.write_text('')
            missing, text = self.run_check(env={'DYNEMOL_AGENT_LAUNCHER': str(launcher)})
        self.assertEqual(missing, 0)
        self.assertIn('everything found', text)

    def test_missing_program_and_launcher(self):
        missing, text = self.run_check(which=lambda name: None if name == 'tleap' else f'/bin/{name}')
        self.assertEqual(missing, 2)
        self.assertIn('MISSING  tleap', text)
        self.assertIn('DYNEMOL_AGENT_LAUNCHER', text)


if __name__ == '__main__':
    unittest.main()
