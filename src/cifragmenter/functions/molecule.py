from pymatgen.core.structure import Structure, Molecule
from rdkit import Chem
import json

def extract_submolecule(mol, indices):
    species = [mol[i].specie for i in indices]
    coords = [mol[i].coords for i in indices]
    site_properties = {}
    if hasattr(mol, 'site_properties'):
        for k, v in mol.site_properties.items():
            site_properties[k] = [v[i] for i in indices]
    return Molecule(species, coords, site_properties=site_properties)

def molgraph_to_rdkit(mol_graph, ligand):
    pmg_mol = mol_graph.molecule
    rd_mol = Chem.RWMol()
    for site in pmg_mol:
        rd_mol.AddAtom(Chem.Atom(site.specie.symbol))
    for i, j in mol_graph.graph.edges():
        rd_mol.AddBond(i, j, Chem.BondType.SINGLE)
    rd_mol = rd_mol.GetMol()
    conf = Chem.Conformer(pmg_mol.num_sites)
    for i, site in enumerate(pmg_mol):
        conf.SetAtomPosition(i, [float(x) for x in site.coords])
    rd_mol.AddConformer(conf)
    
    if ligand:
        for i in range(pmg_mol.num_sites):
            atom = rd_mol.GetAtomWithIdx(i)
            metals = pmg_mol.site_properties.get("metals", [[]] * pmg_mol.num_sites)[i]
            sas = pmg_mol.site_properties.get("solid_angles", [[]] * pmg_mol.num_sites)[i]
            dists = pmg_mol.site_properties.get("distances", [[]] * pmg_mol.num_sites)[i]
            vols = pmg_mol.site_properties.get("poly_volumes", [[]] * pmg_mol.num_sites)[i]
            atom.SetProp("Metals", json.dumps(metals))
            atom.SetProp("SolidAngles", json.dumps(sas))
            atom.SetProp("Distances", json.dumps(dists))
            atom.SetProp("PolyVolumes", json.dumps(vols))
        rd_mol.SetProp("SA", str([json.dumps(pmg_mol.site_properties.get("solid_angles", [[]]*pmg_mol.num_sites)[i]) for i in range(pmg_mol.num_sites)]))
        rd_mol.SetProp("Dist", str([json.dumps(pmg_mol.site_properties.get("distances", [[]]*pmg_mol.num_sites)[i]) for i in range(pmg_mol.num_sites)]))
        rd_mol.SetProp("Metals", str([json.dumps(pmg_mol.site_properties.get("metals", [[]]*pmg_mol.num_sites)[i]) for i in range(pmg_mol.num_sites)]))
        rd_mol.SetProp("PolyVolumes", str([json.dumps(pmg_mol.site_properties.get("poly_volumes", [[]]*pmg_mol.num_sites)[i]) for i in range(pmg_mol.num_sites)]))
        try:
            Chem.SanitizeMol(rd_mol)
            return rd_mol
        except Exception:
            return None
    else:
        try:
            Chem.SanitizeMol(rd_mol)
            rw_mol = Chem.RWMol(rd_mol)
            for bond in rw_mol.GetBonds():
                if bond.GetBondType() == Chem.BondType.DATIVE:
                    bond.SetBondType(Chem.BondType.SINGLE)
            return rw_mol.GetMol()
        except Exception:
            return None