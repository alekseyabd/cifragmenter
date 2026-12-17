import re
from pathlib import Path
import logging
import signal
log = logging.getLogger("cifragmenter")
import traceback
PROJECT_ROOT = Path.cwd()
from cifragmenter.logging_conf import setup_logger, setup_logging
logger = setup_logger('logfile', 'logfile.log')

from .cif_to_lig_fragments import cif_to_lig_fragments
from .cif_to_mol_fragments import PeriodicNetworkError, cif_to_mol_fragments
from .get_cif_meta import get_cif_meta
from .search_dublicates import search_dublicates
from .graph_to_mol import graph_to_mol

import json

def get_donor_properties(mol):
    keys = ("vol_pvd", "face_area", "solid_angel", "dist", "metal_contacts")
    donors = {}

    for atom in mol.GetAtoms():
        properties = atom.GetPropsAsDict()

        # Списки и словари могут храниться как JSON-строки.
        for key in keys:
            value = properties.get(key)
            if isinstance(value, str):
                try:
                    properties[key] = json.loads(value)
                except (ValueError, TypeError):
                    pass

        if any(
            properties.get(key) is not None
            and properties[key] != []
            and properties[key] != {}
            and properties[key] != ""
            for key in keys
        ):
            donors[atom.GetIdx()] = {
                "element": atom.GetSymbol(),
                **properties,
            }

    return donors

def set_cif_meta(mol, cif_meta):
    """Записывает cif_meta в свойства RDKit Mol и возвращает mol."""
    for key, value in cif_meta.items():
        key = str(key)

        if value is None:
            continue
        elif isinstance(value, bool):
            mol.SetBoolProp(key, value)
        elif isinstance(value, int):
            mol.SetIntProp(key, value)
        elif isinstance(value, float):
            mol.SetDoubleProp(key, value)
        elif isinstance(value, str):
            mol.SetProp(key, value)
        else:
            mol.SetProp(key, json.dumps(value, ensure_ascii=False))

    return mol


def cif_to_mols(file_name, first_name, ccdc_chemical_name_systematic, db_code_pattern, min_occ, fragment_type, property, uniq_fragments, average_values):
    cif_molecules = []
    try:
        if fragment_type == "coord":
            fragments = cif_to_lig_fragments(file_name)
        else:
            fragments = cif_to_mol_fragments(file_name)

        cif_meta = get_cif_meta(
            cif_path = file_name,
            db_code = db_code_pattern,
            name = ccdc_chemical_name_systematic,
            cell_volume = "_cell_volume",
            space_group = "_symmetry_space_group_name_H-M"
        )
        for fragment in fragments:
            mol, normalized = graph_to_mol(fragment, cif_meta, fragment_type=fragment_type)
            if mol.GetNumAtoms() > 0:
                mol = set_cif_meta(mol, cif_meta)
                mol.SetBoolProp('normalization_status', normalized)
                cif_molecules.append(mol)
        if uniq_fragments == "chem":
            unique_mols = search_dublicates(cif_molecules, average_values=average_values)
            return unique_mols
        else:
            return cif_molecules
    except ValueError as e:
        logger.exception("Ошибка обработки CIF %s: %s", file_name, e)
        return False
