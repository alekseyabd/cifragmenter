"""SDF с выбранными метаданными и JSON-полем свойств атомов."""

import json
from pathlib import Path
import re

from rdkit import Chem


ATOM_PROPERTIES = (
    "vol_pvd", "face_area", "solid_angel", "dist", "coordination_number",
    "metal_element", "metal_id", "resonance_charge",
)
MOLECULE_PROPERTIES = (
    "db_code", "name", "cell_volume", "space_group", "cif_filename",
    "normalization_status", "formal_charge",
)
ATOM_PROPERTY_FIELD = "atom_properties_json"


def merge_sdf(input_files, output_file):
    """Объединить SDF со сквозными номерами записей в заголовках свойств.

    Блоки атомов/связей и значения свойств копируются без изменений.
    Меняется только номер вида (1) после > <имя_свойства>.
    """
    paths = [Path(filename).resolve() for filename in input_files]
    output = Path(output_file).resolve()
    if not paths:
        raise ValueError("Список входных файлов пуст")
    if output in paths:
        raise ValueError("Выходной файл не должен совпадать с входным")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    header = re.compile(rb"^(>[ \t]*<[^>\r\n]+>[ \t]*)\([0-9]+\)")
    record_number = 1
    with output.open("wb") as destination:
        for path in paths:
            last_line = b""
            with path.open("rb") as source:
                for line in source:
                    destination.write(header.sub(
                        lambda match: match.group(1) + f"({record_number})".encode("ascii"), line,
                    ))
                    if line.strip() == b"$$$$":
                        record_number += 1
                    last_line = line
            if last_line and not last_line.endswith(b"\n"):
                destination.write(b"\n")
    return output


def get_metal_ids(atom):
    """Вернуть индексы металлов по контактам, включая старые молекулы."""
    if atom.HasProp("metal_id"):
        value = json.loads(atom.GetProp("metal_id"))
        return value if isinstance(value, list) else [value]
    if atom.HasProp("metal_contacts"):
        contacts = json.loads(atom.GetProp("metal_contacts"))
        return [contact.get("metal_id", contact.get("metal_unit_cell_site_index"))
                for contact in contacts]
    return []


def write_sdf(molecules, filename):
    """Записать выбранные свойства, не изменяя исходные молекулы.

    Свойства атомов хранятся в atom_properties_json, по одному словарю
    на каждый атом. Сохраняются типы скаляров и строк, включая JSON-строки
    списков, которые создаёт graph_to_mol. Отсутствующие свойства пропускаются.
    """
    with Chem.SDWriter(str(filename)) as writer:
        writer.SetProps([*MOLECULE_PROPERTIES, ATOM_PROPERTY_FIELD])
        for index, mol in enumerate(molecules):
            if mol is None:
                raise ValueError(f"Молекула {index} равна None")
            copy = Chem.Mol(mol)
            values = []
            for atom in copy.GetAtoms():
                properties = atom.GetPropsAsDict(
                    includePrivate=False, includeComputed=False,
                    autoConvertStrings=False,
                )
                selected = {key: properties[key] for key in ATOM_PROPERTIES
                            if key in properties}
                if "metal_id" not in selected:
                    metal_ids = get_metal_ids(atom)
                    if any(index is not None for index in metal_ids):
                        selected["metal_id"] = json.dumps(metal_ids)
                values.append(selected)
            copy.SetProp(ATOM_PROPERTY_FIELD, json.dumps(values, ensure_ascii=False))
            writer.write(copy)


def read_sdf(filename, *, sanitize=True):
    """Прочитать SDF и восстановить выбранные свойства на атомах.

    Явные H сохраняются для соответствия индексов. Для ненормализованных
    молекул при необходимости задайте sanitize=False.
    """
    molecules = []
    supplier = Chem.SDMolSupplier(str(filename), removeHs=False, sanitize=sanitize)
    for index, mol in enumerate(supplier):
        if mol is None:
            raise ValueError(f"Не удалось прочитать запись SDF {index}")
        if mol.HasProp(ATOM_PROPERTY_FIELD):
            values = json.loads(mol.GetProp(ATOM_PROPERTY_FIELD))
            if not isinstance(values, list) or len(values) != mol.GetNumAtoms():
                raise ValueError(f"Некорректное число записей свойств атомов в записи {index}")
            for atom, properties in zip(mol.GetAtoms(), values):
                if not isinstance(properties, dict):
                    raise ValueError(f"Некорректные свойства атома в записи {index}")
                for key, value in properties.items():
                    if key not in ATOM_PROPERTIES:
                        continue
                    if isinstance(value, bool):
                        atom.SetBoolProp(key, value)
                    elif isinstance(value, int):
                        atom.SetIntProp(key, value)
                    elif isinstance(value, float):
                        atom.SetDoubleProp(key, value)
                    elif isinstance(value, str):
                        atom.SetProp(key, value)
                    else:
                        raise ValueError(f"Неподдерживаемое значение {key} в записи {index}")
            mol.ClearProp(ATOM_PROPERTY_FIELD)
        if mol.HasProp("normalization_status"):
            status = mol.GetProp("normalization_status").strip().lower()
            if status not in ("0", "1", "false", "true"):
                raise ValueError(f"Некорректный normalization_status в записи {index}")
            mol.SetBoolProp("normalization_status", status in ("1", "true"))
        if mol.HasProp("formal_charge"):
            mol.SetIntProp("formal_charge", int(mol.GetProp("formal_charge")))
        molecules.append(mol)
    return molecules
