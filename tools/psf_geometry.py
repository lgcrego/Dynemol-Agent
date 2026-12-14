"""Single-molecule geometry from a PSF topology (Mode 2 without a structure file).

The PSF gives the atoms (types, masses, charges) and the bonds, but no coordinates.
The geometry is built with RDKit and only used as the starting shape for Packmol:

    elements      from the PSF masses (nearest standard atomic weight, within 0.1 g/mol)
    connectivity  from the PSF bond list
    bond orders   perceived from connectivity and the net charge (RDKit DetermineBondOrders)
    3D geometry   ETKDG embedding, then MMFF94 (or UFF) optimization when parameters exist

The force field is never touched: the PDB keeps the PSF atom order and types, and the
relaxation stages bring the molecule to the model's own geometry. When the topology
cannot be turned into a molecule (no bonds, several fragments, a mass that is not an
element, bond orders that cannot be assigned) the agent stops and asks for a PDB.
"""
from pathlib import Path

from .errors import AgentError

STAGE = 'psf_geometry'
_FIX_PDB = 'give a single-molecule PDB for this component: --component RES RES.pdb COUNT'


def elements_from_masses(residue, atoms):
    """Chemical symbol of every PSF atom from its mass; AgentError if a mass is not an element."""
    from .prepare_dynemol import STANDARD_MASS, MASS_TOLERANCE
    symbols, bad = [], []
    for i, a in enumerate(atoms, 1):
        element, ref = min(STANDARD_MASS.items(), key=lambda kv: abs(kv[1] - a['mass']))
        if abs(ref - a['mass']) > MASS_TOLERANCE:
            bad.append(f'atom {i} ({a["type"]}): mass {a["mass"]} is not an element '
                       f'(closest {element.capitalize()} {ref})')
        symbols.append(element.capitalize())
    if bad:
        raise AgentError(f'{residue}: the chemical elements cannot be taken from the PSF masses '
                         '(united atoms or modified masses?).', stage=STAGE,
                         where=f'{residue}.psf', details=bad[:5], fix=_FIX_PDB)
    return symbols


def check_topology(residue, psf):
    """Bonds, symbols and net charge for building; the checks that need no RDKit."""
    atoms = psf['atoms']
    symbols = elements_from_masses(residue, atoms)
    n = len(atoms)
    bonds = sorted({tuple(sorted(b)) for b in psf['bonds']})
    if any(not 1 <= j <= n for b in bonds for j in b) or any(i == j for i, j in bonds):
        raise AgentError(f'{residue}.psf: a bond refers to a missing atom or to itself.',
                         stage=STAGE, where=f'{residue}.psf')
    if n > 1 and not bonds:
        raise AgentError(f'{residue}: the PSF has no bonds, so the molecule\'s shape cannot be '
                         'built from it.', stage=STAGE, where=f'{residue}.psf',
                         fix=_FIX_PDB + ' (models without bonds, such as dissociative water, '
                                        'need a structure file).')
    # one connected molecule
    parent = list(range(n + 1))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in bonds:
        parent[find(i)] = find(j)
    fragments = len({find(i) for i in range(1, n + 1)})
    if fragments != 1:
        raise AgentError(f'{residue}: the PSF bonds describe {fragments} separate fragments, '
                         'not one molecule.', stage=STAGE, where=f'{residue}.psf',
                         fix='give each molecule its own residue, or ' + _FIX_PDB)
    charge = sum(a['charge'] for a in atoms)
    net = round(charge)
    return symbols, bonds, net


def build_geometry(residue, psf, output, seed=12345):
    """Write a single-molecule PDB (PSF order, PSF types, element symbols); returns a summary."""
    symbols, bonds, net = check_topology(residue, psf)
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem, rdDetermineBonds, rdMolDescriptors
    except ImportError as exc:
        raise AgentError('RDKit is needed to build a molecule from its PSF.', stage=STAGE,
                         fix='install the pinned requirements (pip install -r requirements.txt), '
                             'or ' + _FIX_PDB) from exc
    RDLogger.DisableLog('rdApp.*')
    atoms = psf['atoms']
    mol = Chem.RWMol()
    for s in symbols:
        atom = Chem.Atom(s)
        atom.SetNoImplicit(True)          # every atom of the PSF is explicit
        mol.AddAtom(atom)
    for i, j in bonds:
        mol.AddBond(i - 1, j - 1, Chem.BondType.SINGLE)
    mol = mol.GetMol()
    if len(atoms) > 1:
        try:
            rdDetermineBonds.DetermineBondOrders(mol, charge=net, embedChiral=False)
            Chem.SanitizeMol(mol)
        except Exception as exc:
            raise AgentError(f'{residue}: bond orders could not be assigned from the PSF bonds '
                             f'and net charge {net:+d}.', stage=STAGE, where=f'{residue}.psf',
                             details=[str(exc).strip().splitlines()[0] if str(exc).strip() else
                                      type(exc).__name__],
                             fix=_FIX_PDB) from exc
    formal = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    if formal != net:
        raise AgentError(f'{residue}: perceived formal charge {formal:+d} differs from the PSF '
                         f'net charge {net:+d}.', stage=STAGE, where=f'{residue}.psf', fix=_FIX_PDB)
    if len(atoms) > 1:
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed)
        if AllChem.EmbedMolecule(mol, params) != 0:
            params.useRandomCoords = True
            if AllChem.EmbedMolecule(mol, params) != 0:
                raise AgentError(f'{residue}: 3D embedding failed.', stage=STAGE,
                                 where=f'{residue}.psf', fix=_FIX_PDB)
        if AllChem.MMFFHasAllMoleculeParams(mol):
            optimizer = 'MMFF94'
            AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
        elif AllChem.UFFHasAllMoleculeParams(mol):
            optimizer = 'UFF'
            AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
        else:
            optimizer = 'none (ETKDG geometry)'
        xyz = mol.GetConformer().GetPositions()
    else:
        optimizer, xyz = 'none (single atom)', [(0., 0., 0.)]
    lines = [f'ATOM  {i:5d} {a["type"]:>4s} {residue:3s} A{1:4d}    '
             f'{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}          {s.upper():>2s}'
             for i, (a, s, (x, y, z)) in enumerate(zip(atoms, symbols, xyz), 1)]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(f'REMARK   built from {residue}.psf: RDKit bond orders, ETKDG, {optimizer}\n'
                      + '\n'.join(lines) + '\nEND\n')
    orders = {}
    for b in mol.GetBonds():
        key = str(b.GetBondType()).lower()
        orders[key] = orders.get(key, 0) + 1
    return dict(source=f'built from {residue}.psf', optimizer=optimizer, net_charge=net,
                formula=rdMolDescriptors.CalcMolFormula(mol), bond_orders=orders,
                smiles=Chem.MolToSmiles(Chem.RemoveHs(mol)), seed=int(seed))
