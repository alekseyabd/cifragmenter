"""Объединение химически одинаковых молекул с одинаковыми метаданными CIF."""

from collections import Counter, defaultdict
import json
import math

from rdkit import Chem

from .sdf_io import MOLECULE_PROPERTIES, get_metal_ids


AVERAGED_PROPERTIES = ("vol_pvd", "face_area", "solid_angel", "dist", "coordination_number")
_SOURCE_INDEX = "_duplicate_source_index"


def _list_property(atom, key):
    if not atom.HasProp(key):
        return []
    value = atom.GetProp(key)
    try:
        value = json.loads(value)
    except (ValueError, TypeError):
        pass
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _contacts(atom):
    """Контакты по (элемент, номер по возрастанию расстояния)."""
    elements = _list_property(atom, "metal_element")
    values = {key: _list_property(atom, key) for key in AVERAGED_PROPERTIES}
    if not elements:
        if any(values.values()):
            raise ValueError(f"У атома {atom.GetIdx()} есть контактные свойства, но нет metal_element")
        return {}
    if any(not isinstance(element, str) or not element for element in elements):
        raise ValueError(f"Некорректный metal_element у атома {atom.GetIdx()}")
    for key, items in values.items():
        if items and len(items) != len(elements):
            raise ValueError(f"Длина {key} не совпадает с metal_element у атома {atom.GetIdx()}")
        for value in items:
            if value is not None and (isinstance(value, bool)
                    or not isinstance(value, (int, float)) or not math.isfinite(value)):
                raise ValueError(f"Некорректное числовое значение {key} у атома {atom.GetIdx()}")
    metal_ids = get_metal_ids(atom)
    if metal_ids and len(metal_ids) != len(elements):
        raise ValueError(f"Длина metal_id не совпадает с metal_element у атома {atom.GetIdx()}")
    grouped = defaultdict(list)
    for i, element in enumerate(elements):
        record = {key: items[i] if items else None for key, items in values.items()}
        record["metal_id"] = metal_ids[i] if metal_ids else None
        grouped[element].append(record)
    contacts = {}
    for element, records in sorted(grouped.items()):
        if len(records) > 1:
            if any(record["dist"] is None for record in records):
                raise ValueError(f"Для нескольких контактов с {element} нужны значения dist")
            records.sort(key=lambda record: (record["dist"], tuple(
                (record[key] is None, record[key] or 0) for key in AVERAGED_PROPERTIES)))
        for rank, record in enumerate(records):
            contacts[element, rank] = record
    return contacts


def _chemical_copy(mol):
    copy = Chem.Mol(mol)
    for atom in copy.GetAtoms():
        atom.SetIntProp(_SOURCE_INDEX, atom.GetIdx())
        atom.SetAtomMapNum(0)
    try:
        Chem.SanitizeMol(copy)
        return Chem.RemoveHs(copy)
    except:
        return copy


def _best_mapping(reference, other, reference_contacts, other_contacts):
    # Перебор симметричных отображений нужен, чтобы донор не усреднялся
    # с симметричным недонорным атомом при иной нумерации входных атомов.
    matches = other.GetSubstructMatches(reference, uniquify=False,
                                        useChirality=True, maxMatches=100001)
    if len(matches) > 100000:
        raise ValueError("Более 100000 симметричных отображений: неоднозначное сопоставление атомов")
    if not matches:
        raise ValueError("Не удалось сопоставить атомы химических дублей")

    def score(mapping):
        overlap = 0
        difference = 0
        for i, j in enumerate(mapping):
            left = Counter(key[0] for key in reference_contacts[i])
            right = Counter(key[0] for key in other_contacts[j])
            overlap += sum((left & right).values())
            difference += sum((left-right).values()) + sum((right-left).values())
        return -overlap, difference, mapping

    return min(matches, key=score)


def search_dublicates(molecules, average_values="y"):
    """Вернуть новые уникальные Mol со свойствами контактов группы дублей.

    average_values="y": усреднять числовые характеристики контактов.
    average_values="n": для каждого контакта сохранять список исходных
    значений в порядке входных молекул, без усреднения и округления.
    Внешний список соответствует metal_element и порядку контактов;
    внутренний — наблюдениям данного контакта по дублям. Отсутствующие
    значения свойства представлены None, отсутствующий контакт пропускается.

    Дубли должны иметь одинаковый канонический изомерический SMILES
    (без обычных явных H и атомных карт) и одинаковые семь метаданных
    MOLECULE_PROPERTIES. Разные заряды, стереоизомеры и таутомеры не
    объединяются. Отсутствующее метаданное отличается от заданного.

    Атомы сопоставляются по структуре; среди симметричных отображений
    предпочтительно совпадение донорных позиций и типов металлов.
    На каждом атоме контакты разных элементов разделены. Несколько
    контактов одного элемента упорядочиваются по расстоянию, каждый
    усредняется отдельно. Отсутствующее наблюдение не считается нулём.
    КЧ округляется до ближайшего целого, половина — вверх.

    Порядок молекул, геометрия и нумерация атомов берутся у первого
    представителя. Остальные его свойства, включая resonance_charge,
    сохраняются. В агрегированных контактах metal_id содержит исходный
    индекс металла или список разных индексов. Входные молекулы не изменяются.
    """
    if average_values not in ("y", "n"):
        raise ValueError('average_values должен быть "y" или "n"')
    groups = {}
    for index, mol in enumerate(molecules):
        if not isinstance(mol, Chem.Mol):
            raise TypeError(f"Элемент {index} должен быть RDKit Mol")
        try:
            chemical = _chemical_copy(mol)
            key = (Chem.MolToSmiles(chemical, canonical=True, isomericSmiles=True),
                   tuple(mol.GetProp(name) if mol.HasProp(name) else None
                         for name in MOLECULE_PROPERTIES))
            contacts = [_contacts(mol.GetAtomWithIdx(atom.GetIntProp(_SOURCE_INDEX)))
                        for atom in chemical.GetAtoms()]
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f"Молекула {index}: {exc}") from exc
        if key not in groups:
            groups[key] = {"mol": Chem.Mol(mol), "chemical": chemical,
                           "contacts": contacts, "observations": [defaultdict(list)
                           for _ in range(chemical.GetNumAtoms())], "count": 0}
        group = groups[key]
        mapping = (tuple(range(chemical.GetNumAtoms())) if group["count"] == 0
                   else _best_mapping(group["chemical"], chemical, group["contacts"], contacts))
        for i, j in enumerate(mapping):
            for slot, record in contacts[j].items():
                group["observations"][i][slot].append(record)
        group["count"] += 1

    unique = []
    for group in groups.values():
        result = group["mol"]
        for i, observations in enumerate(group["observations"]):
            source = group["chemical"].GetAtomWithIdx(i).GetIntProp(_SOURCE_INDEX)
            atom = result.GetAtomWithIdx(source)
            averaged = []
            for (element, rank), records in sorted(observations.items()):
                record = {"metal_element": element}
                ids = []
                for observation in records:
                    value = observation["metal_id"]
                    for index in value if isinstance(value, list) else [value]:
                        if index is not None and index not in ids:
                            ids.append(index)
                record["metal_id"] = ids[0] if len(ids) == 1 else ids or None
                for key in AVERAGED_PROPERTIES:
                    if average_values == "n":
                        record[key] = [r[key] for r in records]
                        continue
                    numbers = [r[key] for r in records if r[key] is not None]
                    mean = math.fsum(numbers)/len(numbers) if numbers else None
                    record[key] = (math.floor(mean+0.5)
                                   if key == "coordination_number" and mean is not None else mean)
                averaged.append(record)
            if averaged or any(atom.HasProp(key) for key in (*AVERAGED_PROPERTIES, "metal_element", "metal_id", "metal_contacts")):
                for key in (*AVERAGED_PROPERTIES, "metal_element", "metal_id"):
                    atom.SetProp(key, json.dumps([r[key] for r in averaged], ensure_ascii=False))
                atom.SetProp("metal_contacts", json.dumps(averaged, ensure_ascii=False))
        result.SetIntProp("duplicate_count", group["count"])
        unique.append(result)
    return unique
