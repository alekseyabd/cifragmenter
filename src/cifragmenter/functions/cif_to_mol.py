from pymatgen.io.cif import CifParser
from pymatgen.core.periodic_table import Element
import re
from pathlib import Path
import pandas as pd

from .properties import average_nested_props, search_name_ccdc
from .elements import extract_elements, get_species_element
from .voronoi import get_voronoi_polyhedron_angles
from .occupancy import remove_low_occupancy_sites
from .openbabel import OpenBabelToMolGraph
from .dublicates_substruct import remove_duplicates_and_substructures
from .molecule import extract_submolecule, molgraph_to_rdkit

import logging
import signal
log = logging.getLogger("cifragmenter")
import traceback
PROJECT_ROOT = Path.cwd()
from cifragmenter.logging_conf import setup_logger, setup_logging
logger = setup_logger('logfile', 'logfile.log')


def cif_to_mols(file_name, first_name, ccdc_chemical_name_systematic, db_code_pattern, min_occ, fragment_type, property, uniq_fragments, average_values):
    chemical_name_systematic, db_code, db_property = search_name_ccdc(file_name, ccdc_chemical_name_systematic, db_code_pattern, property)
    try:
        CifPars = CifParser(file_name, occupancy_tolerance=6)
        struct = CifPars.get_structures()[0]
        supercell = struct.make_supercell(2,2,2)
        if fragment_type == 'coord':
            for num, site in enumerate(struct):
                elem_match = re.search(r"\] ([a-zA-Z]+)", str(site))
                if elem_match and Element(elem_match.group(1)).is_metal:
                    struct[num].properties['metall'] = num
            SA = [0]*len(supercell)
            Dist = [0]*len(supercell)
            Vpvd = [0]*len(supercell)
            Met = [0]*len(supercell)
            donor_labels = {}
            for i, site in enumerate(supercell):
                elem = get_species_element(site)
                if elem.is_metal:
                    neighbor_angles, poly_volume = get_voronoi_polyhedron_angles(supercell, i)
                    for nbr_idx, angle in neighbor_angles.items():
                        if not supercell[nbr_idx].is_ordered: return []
                        donor_atom = get_species_element(supercell[nbr_idx])
                        label = f"{elem}{i}_{angle}_{poly_volume}"
                        donor_labels.setdefault(nbr_idx, []).append(label)
            for key, val in donor_labels.items():
                Vpvd[key] = float(val[0].split('_')[3])
                Dist[key] = float(val[0].split('_')[2])
                SA[key] = float(val[0].split('_')[1])
                Met[key] = val[0].split('_')[0]
            for p, arr in [('SA', SA), ('Dist', Dist), ('Vpvd', Vpvd), ('Met', Met)]:
                supercell.add_site_property(p, arr)
            all_metals, all_solid_angles, all_distances, all_volumes = [[] for _ in range(len(supercell))], [[] for _ in range(len(supercell))], [[] for _ in range(len(supercell))], [[] for _ in range(len(supercell))]
            for donor_idx, labels in donor_labels.items():
                for label in labels:
                    m, sa, d, v = label.split('_')
                    all_metals[donor_idx].append(m)
                    all_solid_angles[donor_idx].append(float(sa))
                    all_distances[donor_idx].append(float(d))
                    all_volumes[donor_idx].append(float(v))
            metal_indices = [i for i, site in enumerate(supercell) if get_species_element(site).is_metal]
            nonmetal_structure = supercell.copy()
            nonmetal_structure.remove_sites(metal_indices)
            nonmetal_old_indices = [i for i in range(len(supercell)) if i not in metal_indices]
            for p, arr in [('metals', all_metals), ('solid_angles', all_solid_angles), ('distances', all_distances), ('poly_volumes', all_volumes)]:
                nonmetal_structure.add_site_property(p, [arr[i] for i in nonmetal_old_indices])
            supercell = nonmetal_structure
        supercell = remove_low_occupancy_sites(supercell)
        xyz_lines, species, coords = [""], [], []
        for site in supercell:
            skip = False
            if hasattr(site, 'species'):
                for el, occ in site.species.items():
                    if occ < min_occ: skip = True
                if skip: continue
            else:
                if site.specie.symbol == '?': continue
            x, y, z = site.coords
            xyz_lines.append(f"{site.specie.symbol} {x:.6f} {y:.6f} {z:.6f}")
            species.append(site.specie.symbol)
            coords.append(site.coords)
        xyz_lines.insert(0, str(len(species)))
        fragment_graphs = OpenBabelToMolGraph(file_name, xyz_lines, species, coords, supercell)
        if not fragment_graphs: return pd.DataFrame()
        all_molecules = []
        for frag in fragment_graphs:
            rd_mol = molgraph_to_rdkit(frag, fragment_type == 'coord')
            if rd_mol: all_molecules.append(rd_mol)
        return remove_duplicates_and_substructures(all_molecules, chem_uniq=uniq_fragments, fragment_type=fragment_type, cif_name=file_name, db_code=db_code, chemical_name_systematic=chemical_name_systematic, property=db_property, average_values=average_values)
    except Exception as e:
        logger.info(f'❌ Не найдены фрагменты в {file_name}')
        logger.info(traceback.format_exc())
        return pd.DataFrame()