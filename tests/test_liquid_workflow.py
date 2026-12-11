"""Offline checks; no AmberTools, Packmol or Dynemol executable required."""
import tempfile
import unittest
from pathlib import Path
from collections import Counter
from tools.liquid_workflow import box_length, atom_records, validate_packing, write_card, load_preparation, checksum
from tools.pdb_utils import convert_to_dynemol
from tools.card_validation import validate_card
import json


def record(serial, label, element, resid, x):
    return (f'ATOM  {serial:5d} {label:<4s} GOL  {resid:4d}    '
            f'{x:8.3f}{1.:8.3f}{1.:8.3f}{1.:6.2f}{0.:6.2f}          {element:>2s}')


class TestLiquidWorkflow(unittest.TestCase):
    def test_box(self):
        self.assertAlmostEqual(box_length(100, 92.094, 1.261), 22.974978616, places=8)
        with self.assertRaises(ValueError):
            box_length(100, 92.094, 0)

    def test_seed(self):
        seed = Path(__file__).resolve().parents[1]/'molecules/GOL.pdb'
        self.assertEqual(Counter(a[76:78].strip() for a in atom_records(seed)),
                         {'C': 3, 'H': 8, 'O': 3})

    def make_packing(self, root, *, reverse=False, close=False):
        template = root/'GOL.pdb'
        template.write_text('\n'.join([record(1,'C3','C',1,1.),record(2,'OH','O',1,2.),'END'])+'\n')
        rows = [record(1,'C3','C',1,1.),record(2,'OH','O',1,2.),
                record(3,'C3','C',2,2.5 if close else 6.),record(4,'OH','O',2,3.5 if close else 7.)]
        if reverse:
            rows[2:] = rows[2:][::-1]
        raw = root/'packed.pdb'
        raw.write_text('\n'.join(rows)+'\nEND\n')
        box=(23.,)*3
        path=convert_to_dynemol(raw,box,{'C3':'C','OH':'O'},root/'input.pdb')
        return path,template,box

    def test_packing_and_card(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            path,template,box=self.make_packing(root)
            result=validate_packing(path,template,'GOL',2,2.,box)
            self.assertAlmostEqual(result['minimum_distance'],4.)
            card=root/'card.inpt'
            write_card(card,'GOL',2,2,300.,1.)
            checked=validate_card(card,path,system_kind='periodic')
            self.assertTrue(checked.ok,checked.errors)
            self.assertAlmostEqual(checked.dt_fs,.01)

    def test_wrong_order(self):
        with tempfile.TemporaryDirectory() as d:
            path,template,box=self.make_packing(Path(d),reverse=True)
            with self.assertRaisesRegex(ValueError,'atom order'):
                validate_packing(path,template,'GOL',2,2.,box)

    def test_close_contact(self):
        with tempfile.TemporaryDirectory() as d:
            path,template,box=self.make_packing(Path(d),close=True)
            with self.assertRaisesRegex(ValueError,'minimum distance'):
                validate_packing(path,template,'GOL',2,2.,box)

    def test_manifest_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); f=root/'input.pdb'; f.write_text('original')
            (root/'preparation.json').write_text(json.dumps({'files':{'input.pdb':checksum(f)}}))
            load_preparation(root)
            f.write_text('changed')
            with self.assertRaisesRegex(ValueError,'changed'):
                load_preparation(root)

if __name__ == '__main__':
    unittest.main()
