#!/usr/bin/env python3
"""Generate an initial single-molecule geometry from SMILES."""
import argparse
from pathlib import Path
from collections import Counter
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdMolDescriptors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smiles', required=True)
    p.add_argument('--residue', required=True)
    p.add_argument('--output', type=Path, default=Path('molecules'))
    p.add_argument('--seed', type=int, default=12345)
    args = p.parse_args()
    res = args.residue.upper()
    if len(res) != 3 or not res.isascii() or not res.isalnum():
        p.error('Residue must contain three ASCII alphanumeric characters')
    mol = Chem.MolFromSmiles(args.smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        p.error('Expected a valid SMILES for one connected molecule')
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = args.seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise RuntimeError('3D embedding failed')
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        raise RuntimeError('MMFF94 parameters unavailable')
    if AllChem.MMFFOptimizeMolecule(mol, mmffVariant='MMFF94', maxIters=2000) != 0:
        raise RuntimeError('MMFF94 optimization did not converge')
    counts = Counter()
    for atom in mol.GetAtoms():
        s = atom.GetSymbol()
        counts[s] += 1
        name = f'{s}{counts[s]}'
        if len(name) > 4:
            raise RuntimeError('Atom name exceeds PDB field width')
        info = Chem.AtomPDBResidueInfo()
        info.SetName(f'{name:>4}')
        info.SetResidueName(res)
        info.SetResidueNumber(1)
        info.SetIsHeteroAtom(True)
        info.SetOccupancy(1.0)
        atom.SetMonomerInfo(info)
    args.output.mkdir(parents=True, exist_ok=True)
    pdb, sdf = (args.output / f'{res}.{ext}' for ext in ('pdb', 'sdf'))
    if pdb.exists() or sdf.exists():
        raise FileExistsError('Refusing to overwrite existing structure files')
    block = Chem.MolToPDBBlock(mol, flavor=8)
    pairs = []
    for line in block.splitlines():
        if line.startswith('CONECT'):
            ids = [int(line[i:i+5]) for i in range(6,len(line),5) if line[i:i+5].strip()]
            pairs.extend(tuple(sorted((ids[0], j))) for j in ids[1:])
    expected = {tuple(sorted((b.GetBeginAtomIdx()+1,b.GetEndAtomIdx()+1))) for b in mol.GetBonds()}
    if set(pairs) != expected or len(pairs) != len(expected):
        raise RuntimeError('PDB connectivity validation failed')
    pdb.write_text(block)
    mol.SetProp('_Name', res)
    mol.SetProp('SMILES', Chem.MolToSmiles(Chem.RemoveHs(mol)))
    mol.SetProp('RDKit_version', rdBase.rdkitVersion)
    mol.SetProp('random_seed', str(args.seed))
    mol.SetProp('geometry_method', 'ETKDGv3 + MMFF94')
    with Chem.SDWriter(str(sdf)) as writer:
        writer.write(mol)
    print(f'{res}: {rdMolDescriptors.CalcMolFormula(mol)}, {mol.GetNumAtoms()} atoms, {mol.GetNumBonds()} bonds, charge {Chem.GetFormalCharge(mol)}')
    print(f'MMFF94 converged; PDB connectivity verified. RDKit {rdBase.rdkitVersion}')

if __name__ == '__main__':
    main()
