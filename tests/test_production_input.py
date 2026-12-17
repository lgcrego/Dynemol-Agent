"""dynemol_agent.production_input: hand-off written only after a passed production check."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from dynemol_agent.errors import AgentError
from dynemol_agent.production_input import write_production_input

FIXTURE = Path(__file__).parent/'fixtures/clb_relax_internal_T'
STATS = {'temperature_internal_K': dict(mean=300.4, block_se=.6, drift=.1)}


def shifted(line, dx):
    x, y, z = (float(line[i:i+8]) for i in (30, 38, 46))
    return line[:30] + f'{x+dx:8.3f}{y:8.3f}{z:8.3f}' + line[54:]


class ProductionInputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)/'RUN'
        self.check = self.root/'thermalization/production_check'
        self.check.mkdir(parents=True)
        card = (FIXTURE/'card.inpt').read_text()
        for a, b in (('t_f = 20', 't_f = 10'), ('n_t = 200000', 'n_t = 100000'),
                     ('thermal_relaxation_time = 0.01', 'thermal_relaxation_time = 0.1'),
                     ('pressure_relaxation_time = 0.005', 'pressure_relaxation_time = 0.1')):
            card = card.replace(a, b)
        (self.check/'card.inpt').write_text(card)
        shutil.copy(FIXTURE/'input.pdb', self.check/'input.pdb')
        shutil.copy(FIXTURE/'velocity_MM.out', self.check/'velocity_MM.out')
        shutil.copy(FIXTURE/'CLB.psf', self.check/'CLB.psf')
        (self.check/'input.prm').write_text('prm\n')
        atoms = [l for l in (FIXTURE/'input.pdb').read_text().splitlines() if l.startswith('ATOM')]
        # Dynemol frames: element field differs from the prepared file (not reliable).
        frame = lambda t, m, dx, cell: (f'TITLE     t = {t:.6f}\n{cell}\nMODEL {m:8d}\n'
            + '\n'.join(shifted(a, dx)[:76] + ' X' for a in atoms) + '\nMASTER\nEND\n')
        self.cell = 'CRYST1   25.611   25.611   25.611  90.00  90.00  90.00        P 1   1'
        (self.check/'frames.pdb').write_text('Dynemol trajectory\n'
            + frame(9., 90000, .5, self.cell) + frame(10., 100000, 1., self.cell))
        self.decide('passes_screening', 'passes_screening')

    def decide(self, action, check):
        d = dict(decision=dict(action=action, reason='r'))
        if check is not None:
            d['production_check'] = dict(status=check, failing=[] if check == 'passes_screening'
                                         else ['internal_temperature'], directory=str(self.check),
                                         assessment=dict(statistics=STATS))
        (self.root/'thermalization/final_decision.json').write_text(json.dumps(d))

    def test_writes_complete_input_from_final_instant(self):
        out = write_production_input(self.root)
        self.assertEqual(out, self.root/'production_input')
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ['CLB.psf', 'card.inpt', 'input.pdb', 'input.prm', 'production.json',
                          'velocity_MM.inpt'])
        self.assertEqual((out/'card.inpt').read_text(), (self.check/'card.inpt').read_text())
        self.assertEqual((out/'velocity_MM.inpt').read_bytes(), (self.check/'velocity_MM.out').read_bytes())
        pdb = (out/'input.pdb').read_text().splitlines()
        self.assertEqual(pdb[1], self.cell)                     # final (post-NPT) box
        first = (FIXTURE/'input.pdb').read_text().splitlines()[2]
        self.assertEqual(pdb[2], shifted(first, 1.))            # last frame, prepared element field
        self.assertTrue(pdb[2].rstrip().endswith('CL'))
        self.assertEqual(pdb[-2:], ['MASTER', 'END'])
        rec = json.loads((out/'production.json').read_text())
        self.assertEqual(rec['source_time_ps'], 10.)
        self.assertAlmostEqual(rec['card']['dt_fs'], .1)
        self.assertEqual(rec['card']['ensemble'], 'NPT')
        self.assertEqual(set(rec['files']), {'card.inpt', 'input.pdb', 'velocity_MM.inpt',
                                             'input.prm', 'CLB.psf'})
        self.assertAlmostEqual(rec['production_check']['temperature_internal_K']['two_se'], 1.2)
        self.assertFalse([p for p in self.root.iterdir() if p.name.startswith('.production_input')])

    def test_nothing_written_when_check_fails(self):
        self.decide('passes_screening', 'continue_relaxation')
        with self.assertRaisesRegex(AgentError, 'did not pass'):
            write_production_input(self.root)
        self.assertFalse((self.root/'production_input').exists())

    def test_nothing_written_without_check_or_failed_thermalization(self):
        for action, check in (('passes_screening', None), ('stop_budget', None)):
            self.decide(action, check)
            with self.assertRaises(AgentError):
                write_production_input(self.root)
            self.assertFalse((self.root/'production_input').exists())

    def test_last_frame_must_be_last_step(self):
        text = (self.check/'frames.pdb').read_text()
        (self.check/'frames.pdb').write_text(text.replace('t = 10.000000', 't = 9.500000'))
        with self.assertRaisesRegex(AgentError, 'different instants'):
            write_production_input(self.root)
        self.assertFalse((self.root/'production_input').exists())

    def test_never_overwrites(self):
        write_production_input(self.root)
        with self.assertRaisesRegex(AgentError, 'already exists'):
            write_production_input(self.root)


    def test_thermalize_withholds_hand_off_without_failing(self):
        from unittest.mock import patch
        import io, contextlib
        from dynemol_agent import liquid_workflow as lw, thermalization, production_input
        self.decide('passes_screening', 'continue_relaxation')
        buf = io.StringIO()
        with patch.object(lw, 'load_preparation', return_value=dict(residue='CLB')), \
             patch.object(lw, 'thermalization_source', return_value=self.check), \
             patch.object(thermalization, 'run_thermalization', return_value={'ok': 1}), \
             contextlib.redirect_stdout(buf):
            self.assertEqual(lw.thermalize(self.root, 'x', False), {'ok': 1})
        self.assertIn('production input   not written: the production check did not pass', buf.getvalue())
        self.assertFalse((self.root/'production_input').exists())
        self.decide('passes_screening', 'passes_screening')
        with patch.object(lw, 'load_preparation', return_value=dict(residue='CLB')), \
             patch.object(lw, 'thermalization_source', return_value=self.check), \
             patch.object(thermalization, 'run_thermalization', return_value={'ok': 1}), \
             contextlib.redirect_stdout(buf):
            lw.thermalize(self.root, 'x', False)
        self.assertTrue((self.root/'production_input/production.json').is_file())


if __name__ == '__main__':
    unittest.main()
