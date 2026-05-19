from .molecule import extract_submolecule, molgraph_to_rdkit


import openbabel
from openbabel import pybel
from pymatgen.core.structure import Structure, Molecule
from pymatgen.analysis.graphs import MoleculeGraph
import networkx as nx
from pathlib import Path
import traceback

PROJECT_ROOT = Path.cwd()
from cifragmenter.logging_conf import setup_logger, setup_logging
logger = setup_logger('logfile', 'logfile.log')

def OpenBabelToMolGraph(file_name, xyz_lines, species, coords, supercell):
    try:
        xyz_text = "\n".join(xyz_lines)
        ob_mol = pybel.readstring("xyz", xyz_text)
        bonds = {}
        for bond in pybel.ob.OBMolBondIter(ob_mol.OBMol):
            i = bond.GetBeginAtomIdx() - 1
            j = bond.GetEndAtomIdx() - 1
            bonds[(i, j)] = None

        molecule = Molecule(species, coords)
        if hasattr(supercell, 'site_properties') and 'metals' in supercell.site_properties:
            molecule.add_site_property("metals", supercell.site_properties["metals"])
            molecule.add_site_property("solid_angles", supercell.site_properties["solid_angles"])
            molecule.add_site_property("distances", supercell.site_properties["distances"])
            molecule.add_site_property("poly_volumes", supercell.site_properties["poly_volumes"])

        mg = MoleculeGraph.from_edges(molecule=molecule, edges=bonds)
 
        G = mg.graph.to_undirected()

        fragment_graphs = []
        for comp in nx.connected_components(G):
            nodes = sorted(comp)
            sub_G = nx.subgraph(G, nodes)
            sub_mol = extract_submolecule(molecule, nodes)
            global_to_local = {global_idx: local_idx for local_idx, global_idx in enumerate(nodes)}
            local_edges = [(global_to_local[i], global_to_local[j]) for i, j in sub_G.edges()]
            edges = {e: None for e in local_edges}
            frag_mg = MoleculeGraph.from_edges(molecule=sub_mol, edges=edges)
            fragment_graphs.append(frag_mg)
        return fragment_graphs
    except Exception as e:
        logger.info(traceback.format_exc())
        return []