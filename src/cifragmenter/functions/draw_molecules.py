"""Рисунок среза списка RDKit-молекул с подсветкой донорных атомов."""

from io import BytesIO
import json
from math import ceil
from textwrap import fill

from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D


def _is_donor(atom):
    for key in ("metal_contacts", "vol_pvd", "face_area", "solid_angel", "dist"):
        if not atom.HasProp(key):
            continue
        value = atom.GetProp(key)
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            pass
        if value is None:
            continue
        if isinstance(value, (list, dict, str)) and not value:
            continue
        return True
    return False


def _format_atom_property(value):
    """Подпись без скобок списков, с двумя знаками после точки."""
    if isinstance(value, str):
        value = value.strip()
        if value in ("", "None", "null"):
            return ""
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            try:
                value = float(value)
            except ValueError:
                return value
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        parts = [_format_atom_property(item) for item in value]
        separator = "; " if any(isinstance(item, (list, tuple)) for item in value) else ", "
        return separator.join(part for part in parts if part)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.2f}"
    return str(value)


def draw_molecules(
    molecules: list[Chem.Mol],
    start: int = 0,
    count: int = 12,
    *,
    mols_per_row: int = 3,
    sub_img_size: tuple[int, int] = (350, 300),
    remove_hs: bool = True,
    show_atom_indices: bool = False,
    atom_property: str | None = None,
    donor_color: tuple[float, float, float] = (1.0, 0.65, 0.25),
) -> Image.Image:
    """Нарисовать molecules[start:start+count] и вернуть PIL.Image.

    Доноры выделяются оранжевым по непустым донорным свойствам, включая
    JSON-списки из graph_to_mol. Пустые списки и None донорами не считаются;
    числовое значение 0 считается установленным свойством.
    Под каждой молекулой выводятся свойства name, db_code и target_charge.
    Отсутствующие значения заменяются на N/A, длинные имена переносятся.
    atom_property задаёт имя свойства для подписи рядом с каждым атомом,
    у которого оно есть. Например, "solid_angel" или "metal_element".
    Числа выводятся с двумя знаками после точки, списки — без скобок.
    Вложенные списки контактов разделяются точкой с запятой.
    Пустые значения и списки не подписываются.
    При None дополнительные подписи не добавляются.

    Удаление H и вычисление 2D-координат выполняются на копиях. Если H сам
    отмечен как донор, H данной молекулы не скрываются. Исходные молекулы
    и их координаты/свойства не меняются. Нормализация не выполняется.
    Срез за концом списка сокращается; пустой срез вызывает ValueError.
    """
    for name, value, minimum in (("start", start, 0), ("count", count, 1),
                                  ("mols_per_row", mols_per_row, 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} должен быть целым числом >= {minimum}")
    if (len(sub_img_size) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in sub_img_size)):
        raise ValueError("sub_img_size должен содержать две положительные целые величины")
    if len(donor_color) != 3 or any(not 0 <= v <= 1 for v in donor_color):
        raise ValueError("donor_color должен содержать три RGB-компоненты от 0 до 1")
    if atom_property is not None and (not isinstance(atom_property, str) or not atom_property.strip()):
        raise ValueError("atom_property должен быть непустой строкой или None")

    selected = molecules[start:start + count]
    if not selected:
        raise ValueError("Выбран пустой срез списка молекул")

    drawings, highlights, colors, legends = [], [], [], []
    for index, original in enumerate(selected, start):
        if not isinstance(original, Chem.Mol) or original.GetNumAtoms() == 0:
            raise ValueError(f"Элемент {index} должен быть непустой молекулой RDKit")
        mol = Chem.Mol(original)
        if remove_hs and not any(a.GetAtomicNum() == 1 and _is_donor(a) for a in mol.GetAtoms()):
            mol = Chem.RemoveHs(mol, sanitize=False)
        mol.UpdatePropertyCache(strict=False)
        rdDepictor.Compute2DCoords(mol)
        mol = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=False, addChiralHs=False)
        if atom_property is not None:
            for atom in mol.GetAtoms():
                note = atom.GetProp(atom_property) if atom.HasProp(atom_property) else None
                if atom.HasProp("atomNote"):
                    atom.ClearProp("atomNote")
                note = _format_atom_property(note)
                if note:
                    atom.SetProp("atomNote", note)
        donors = [atom.GetIdx() for atom in mol.GetAtoms() if _is_donor(atom)]
        drawings.append(mol)
        highlights.append(donors)
        colors.append({i: donor_color for i in donors})
        name = original.GetProp("name") if original.HasProp("name") else "N/A"
        if name.strip() in ("", "null", "None"):
            name = "N/A"
        charge = original.GetProp("target_charge") if original.HasProp("target_charge") else "N/A"
        db_code = original.GetProp("cif_filename") if original.HasProp("cif_filename") else "N/A"
        if db_code.strip() in ("", "null", "None"):
            db_code = "N/A"
        legends.append(
            fill(f"name: {name}", width=max(16, sub_img_size[0] // 8))
            + "\n" + fill(f"db_code: {db_code}", width=max(16, sub_img_size[0] // 8))
            + f"\ntarget_charge: {charge}"
        )

    columns = min(mols_per_row, len(drawings))
    width, height = sub_img_size
    drawer = rdMolDraw2D.MolDraw2DCairo(
        columns * width, ceil(len(drawings) / columns) * height, width, height
    )
    drawer.drawOptions().prepareMolsBeforeDrawing = False
    drawer.drawOptions().addAtomIndices = show_atom_indices
    max_lines = max(legend.count("\n") + 1 for legend in legends)
    drawer.drawOptions().legendFraction = min(0.45, max(0.18, 0.055 * max_lines))
    drawer.DrawMolecules(
        drawings,
        legends=legends,
        highlightAtoms=highlights,
        highlightBonds=[[] for _ in drawings],
        highlightAtomColors=colors,
    )
    drawer.FinishDrawing()
    with Image.open(BytesIO(drawer.GetDrawingText())) as result:
        return result.copy()
