"""Single-molecule starting geometry from SMILES (Mode 1, used inside `prepare`).

RDKit builds the molecule with explicit hydrogens, embeds it (ETKDGv3) and optimizes
it with MMFF94. The geometry is only the starting shape for AM1-BCC charges and
Packmol; the force field comes from GAFF2 through AmberTools.
"""
from collections import Counter
from pathlib import Path

from .errors import AgentError

STAGE = 'smiles'


def canonical_smiles(smiles):
    """RDKit canonical SMILES of one connected molecule, or an AgentError."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        raise AgentError(f'RDKit cannot read the SMILES {smiles!r}.', stage=STAGE,
                         fix='check the SMILES string (quote it in the shell, e.g. --smiles "CC#N").')
    if len(Chem.GetMolFrags(mol)) != 1:
        raise AgentError(f'The SMILES {smiles!r} describes {len(Chem.GetMolFrags(mol))} separate '
                         'fragments; Mode 1 prepares one neutral molecule.', stage=STAGE,
                         fix='give one connected molecule; mixtures and salts go through Mode 2.')
    return Chem.MolToSmiles(mol)


def smiles_to_structure(smiles, residue, output_dir, seed=12345):
    """Write RES.pdb (atom names = element + index, elements in columns 77-78) and RES.sdf.

    Returns a summary dict (canonical SMILES, formula, counts, RDKit version, method).
    """
    from rdkit import Chem, rdBase
    from rdkit.Chem import AllChem, rdMolDescriptors
    canonical = canonical_smiles(smiles)
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if Chem.GetFormalCharge(mol) != 0:
        raise AgentError(f'The SMILES {smiles!r} has formal charge {Chem.GetFormalCharge(mol):+d}; '
                         'Mode 1 prepares neutral molecules only.', stage=STAGE,
                         fix='charged species and ions go through Mode 2 with their force field.')
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise AgentError('RDKit could not embed the molecule in 3D.', stage=STAGE,
                         fix='check the SMILES; for unusual molecules supply a structure and force field '
                             '(Mode 2).')
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        raise AgentError('MMFF94 has no parameters for this molecule, so no starting geometry is made.',
                         stage=STAGE, fix='use Mode 2 with a supplied structure and force field.')
    if AllChem.MMFFOptimizeMolecule(mol, mmffVariant='MMFF94', maxIters=2000) != 0:
        raise AgentError('The MMFF94 geometry optimization did not converge.', stage=STAGE,
                         fix='try another --seed, or use Mode 2 with a supplied structure.')
    counts = Counter()
    for atom in mol.GetAtoms():
        s = atom.GetSymbol()
        counts[s] += 1
        name = f'{s}{counts[s]}'
        if len(name) > 4:
            raise AgentError(f'Atom name {name} exceeds the 4-character PDB field.', stage=STAGE,
                             fix='molecules with this many atoms of one element are outside Mode 1.')
        info = Chem.AtomPDBResidueInfo()
        info.SetName(f'{name:>4}')
        info.SetResidueName(residue)
        info.SetResidueNumber(1)
        info.SetIsHeteroAtom(True)
        info.SetOccupancy(1.0)
        atom.SetMonomerInfo(info)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdb, sdf = output_dir/f'{residue}.pdb', output_dir/f'{residue}.sdf'
    block = Chem.MolToPDBBlock(mol, flavor=8)
    pairs = []
    for line in block.splitlines():
        if line.startswith('CONECT'):
            ids = [int(line[i:i+5]) for i in range(6, len(line), 5) if line[i:i+5].strip()]
            pairs.extend(tuple(sorted((ids[0], j))) for j in ids[1:])
    expected = {tuple(sorted((b.GetBeginAtomIdx()+1, b.GetEndAtomIdx()+1))) for b in mol.GetBonds()}
    if set(pairs) != expected or len(pairs) != len(expected):
        raise AgentError('The PDB written by RDKit lost bonds (CONECT check).', stage=STAGE, where=pdb)
    pdb.write_text(block)
    method = 'ETKDGv3 + MMFF94'
    mol.SetProp('_Name', residue)
    mol.SetProp('SMILES', canonical)
    mol.SetProp('RDKit_version', rdBase.rdkitVersion)
    mol.SetProp('random_seed', str(seed))
    mol.SetProp('geometry_method', method)
    with Chem.SDWriter(str(sdf)) as writer:
        writer.write(mol)
    return dict(smiles=smiles, canonical_smiles=canonical,
                formula=rdMolDescriptors.CalcMolFormula(mol), atoms=mol.GetNumAtoms(),
                bonds=mol.GetNumBonds(), rdkit_version=rdBase.rdkitVersion, seed=int(seed),
                geometry_method=method, pdb=str(pdb), sdf=str(sdf))
