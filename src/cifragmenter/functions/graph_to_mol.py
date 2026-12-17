"""Назначение зарядов доноров и восстановление кратностей через RDKit."""

from itertools import combinations
import json

import networkx as nx
import numpy as np
from pymatgen.analysis.graphs import MoleculeGraph
from pymatgen.core.periodic_table import Element
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds


_DONOR_KEYS = ("vol_pvd", "face_area", "solid_angel", "dist")
_RADICAL_KEYS = ("num_radical_electrons", "radical_electrons", "NumRadicalElectrons")


class _NonDonorCarbonChargeError(ValueError):
    """После подбора кратностей появился новый заряд на недонорном C."""


def _set_property(target, key, value):
    if isinstance(value, (bool, np.bool_)):
        target.SetBoolProp(key, bool(value))
    elif isinstance(value, (int, np.integer)):
        target.SetIntProp(key, int(value))
    elif isinstance(value, (float, np.floating)):
        target.SetDoubleProp(key, float(value))
    elif isinstance(value, str):
        target.SetProp(key, value)
    else:
        target.SetProp(key, json.dumps(
            value, ensure_ascii=False,
            default=lambda obj: obj.tolist() if hasattr(obj, "tolist") else str(obj),
        ))


def _present(value):
    if value is None:
        return False
    if isinstance(value, (list, tuple, dict, str, np.ndarray)):
        return len(value) > 0
    return True


def _donor_geometry(molecule, graph, index):
    vectors = [molecule[j].coords - molecule[index].coords for j in graph[index]]
    if any(np.linalg.norm(vector) < 1e-8 for vector in vectors):
        raise ValueError("Совпадающие координаты связанных атомов")
    if len(vectors) < 2:
        return "unknown", None
    minimum_angle = min(
        float(np.degrees(np.arccos(np.clip(
            np.dot(a, b) / (np.linalg.norm(a)*np.linalg.norm(b)), -1, 1
        )))) for a, b in combinations(vectors, 2)
    )
    kind = "sp" if minimum_angle >= 150 else "sp2" if minimum_angle >= 115 else "sp3"
    return kind, minimum_angle


def _with_missing_hydrogens(base, charges, donors):
    """Геометрическая гипотеза кратностей только для расчёта недостающих H.

    AddHs на исходных SINGLE-связях насыщает также карбонилы и ароматические
    кольца. Поэтому сначала задаём локальные кратности; окончательный подбор
    всё равно выполняет DetermineBondOrders с исходным суммарным зарядом.
    """
    probe = Chem.Mol(base)
    positions = probe.GetConformer().GetPositions()
    for atom in probe.GetAtoms():
        atom.SetFormalCharge(charges[atom.GetIdx()])
        atom.SetNumRadicalElectrons(0)
        # Наличие явных H у центра считаем свидетельством уже заданной
        # протонизации. Не дополняем P/S до их повышенных валентностей.
        eligible = (atom.GetSymbol() in ("C", "N", "O")
                    and atom.GetIdx() not in donors
                    and not any(n.GetAtomicNum() == 1 for n in atom.GetNeighbors())
                    and not (atom.GetSymbol() == "N" and any(
                        n.GetSymbol() == "O" for n in atom.GetNeighbors())))
        if eligible and atom.GetSymbol() == "C" and atom.GetDegree() == 3:
            vectors = [positions[n.GetIdx()]-positions[atom.GetIdx()] for n in atom.GetNeighbors()]
            angles = [np.degrees(np.arccos(np.clip(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)), -1, 1)))
                      for a,b in combinations(vectors,2)]
            if min(angles) >= 115:
                eligible = False  # Плоский C с тремя соседями не имеет H.
        atom.SetNoImplicit(not eligible)
    # Карбоксилаты, сложные эфиры и пары S: кратность у нейтрального
    # концевого гетероатома, отрицательный гетероатом остаётся с SINGLE.
    for atom in probe.GetAtoms():
        if atom.GetSymbol() != "C":
            continue
        ends = [n for n in atom.GetNeighbors()
                if n.GetSymbol() in ("O", "S") and n.GetDegree() == 1
                and n.GetFormalCharge() == 0
                and (np.linalg.norm(positions[n.GetIdx()]-positions[atom.GetIdx()])
                     < (1.36 if n.GetSymbol() == "O" else 1.80)
                     or (atom.GetDegree() == 3 and sum(
                         x.GetSymbol() == n.GetSymbol() for x in atom.GetNeighbors()) == 2))]
        if ends:
            end = min(ends, key=lambda n: np.linalg.norm(positions[n.GetIdx()]-positions[atom.GetIdx()]))
            probe.GetBondBetweenAtoms(atom.GetIdx(), end.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
    # Короткие связи C/C и C/N дают геометрическую гипотезу кратности.
    for bond in probe.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if {a.GetSymbol(), b.GetSymbol()} not in ({"C"}, {"C", "N"}):
            continue
        length = np.linalg.norm(positions[a.GetIdx()]-positions[b.GetIdx()])
        if length < 1.25:
            bond.SetBondType(Chem.BondType.TRIPLE)
        elif length < 1.40:
            bond.SetBondType(Chem.BondType.DOUBLE)
    # Равные короткие связи ароматического кольца нельзя все сделать двойными.
    for ring in Chem.GetSymmSSSR(probe):
        indices = list(ring)
        edges = list(zip(indices, indices[1:]+indices[:1]))
        if (len(indices) in (5, 6)
                and all(probe.GetAtomWithIdx(i).GetSymbol() in ("C", "N") for i in indices)
                and all(1.25 < np.linalg.norm(positions[i]-positions[j]) < 1.47 for i,j in edges)):
            for i in indices:
                probe.GetAtomWithIdx(i).SetIsAromatic(True)
            for i,j in edges:
                bond = probe.GetBondBetweenAtoms(i,j)
                bond.SetBondType(Chem.BondType.AROMATIC)
                bond.SetIsAromatic(True)
    probe.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(probe)
    hydrated = Chem.AddHs(probe, addCoords=True)
    if hydrated.GetNumAtoms() == base.GetNumAtoms():
        raise ValueError("Не найдены недостающие атомы H")
    for atom in hydrated.GetAtoms():
        if atom.GetIdx() >= base.GetNumAtoms():
            atom.SetBoolProp("added_hydrogen", True)
            atom.SetIntProp("assigned_formal_charge", 0)
            atom.SetIntProp("assigned_radical_electrons", 0)
        atom.SetFormalCharge(0)
        atom.SetNumRadicalElectrons(0)
        atom.SetIsAromatic(False)
        atom.SetNoImplicit(True)
    for bond in hydrated.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
    hydrated.UpdatePropertyCache(strict=False)
    return hydrated


def _carboxyl_groups(molecule, graph):
    groups = []
    for carbon, site in enumerate(molecule):
        if site.specie.symbol != "C" or graph.degree(carbon) != 3:
            continue
        neighbors = list(graph[carbon])
        oxygens = [i for i in neighbors if molecule[i].specie.symbol == "O"]
        if (len(oxygens) == 2 and all(graph.degree(o) == 1 for o in oxygens)
                and any(molecule[i].specie.symbol in ("C", "H") for i in neighbors)):
            shorter, longer = sorted(oxygens, key=lambda o: (molecule.get_distance(carbon, o), o))
            groups.append((carbon, shorter, longer))
    return groups


def _thiocarbamate_groups(molecule, graph):
    """Группы S–C(–N)–S с двумя концевыми S (дитиокарбаматный фрагмент)."""
    groups = []
    for carbon, site in enumerate(molecule):
        if site.specie.symbol != "C" or graph.degree(carbon) != 3:
            continue
        neighbors = list(graph[carbon])
        sulfurs = [i for i in neighbors if molecule[i].specie.symbol == "S"]
        if (len(sulfurs) == 2 and all(graph.degree(s) == 1 for s in sulfurs)
                and any(molecule[i].specie.symbol == "N" for i in neighbors)):
            shorter, longer = sorted(sulfurs, key=lambda s: (molecule.get_distance(carbon, s), s))
            groups.append((carbon, shorter, longer))
    return groups


def _sulfonamidate_groups(molecule, graph):
    """Группы R–SO2–N с двумя явно заданными соседями у N, включая недонорные."""
    groups = []
    for sulfur, site in enumerate(molecule):
        if site.specie.symbol != "S" or graph.degree(sulfur) != 4:
            continue
        neighbors = list(graph[sulfur])
        oxygens = [i for i in neighbors if molecule[i].specie.symbol == "O" and graph.degree(i) == 1]
        nitrogens = [i for i in neighbors if molecule[i].specie.symbol == "N" and graph.degree(i) == 2]
        carbons = [i for i in neighbors if molecule[i].specie.symbol == "C"]
        if len(oxygens) == 2 and len(nitrogens) == 1 and len(carbons) == 1:
            groups.append((sulfur, nitrogens[0], tuple(oxygens)))
    return groups


def _terminal_donor_oxygens(molecule, graph, donors, groups):
    """Концевые донорные O вне карбоксилатной, нитратной и сульфатной групп."""
    carboxyl_oxygens = {o for _, a, b in groups for o in (a, b)}
    result = set()
    for index in donors:
        if (molecule[index].specie.symbol != "O" or graph.degree(index) != 1
                or index in carboxyl_oxygens):
            continue
        center = next(iter(graph[index]))
        neighbors = list(graph[center])
        all_oxygen = all(molecule[i].specie.symbol == "O" for i in neighbors)
        symbol = molecule[center].specie.symbol
        if all_oxygen and ((symbol == "N" and len(neighbors) == 3)
                           or (symbol == "S" and len(neighbors) == 4)):
            continue
        result.add(index)
    return result


def _terminal_donor_sulfurs(molecule, graph, donors, groups):
    """Концевые донорные S, не принадлежащие группе S–C(–N)–S."""
    grouped = {s for _, a, b in groups for s in (a, b)}
    return {i for i in donors if molecule[i].specie.symbol == "S"
            and graph.degree(i) == 1 and i not in grouped}


def _terminal_donor_seleniums(molecule, graph, donors):
    """Концевые донорные Se вне селената (Se с четырьмя соседями O)."""
    selenate_centers = {i for i, site in enumerate(molecule)
                       if site.specie.symbol == "Se" and graph.degree(i) == 4
                       and all(molecule[j].specie.symbol == "O" for j in graph[i])}
    return {i for i in donors if molecule[i].specie.symbol == "Se"
            and graph.degree(i) == 1 and i not in selenate_centers}


def _cyanate_donor_nitrogens(molecule, graph, donors):
    """Донорные N в изолированных анионных группах N–C–O / N–C–S."""
    result = set()
    for nitrogen in donors:
        if molecule[nitrogen].specie.symbol != "N" or graph.degree(nitrogen) != 1:
            continue
        carbon = next(iter(graph[nitrogen]))
        if molecule[carbon].specie.symbol != "C" or graph.degree(carbon) != 2:
            continue
        other = next(i for i in graph[carbon] if i != nitrogen)
        if molecule[other].specie.symbol in ("O", "S") and graph.degree(other) == 1:
            result.add(nitrogen)
    return result


def _planar_ring_donor_nitrogens(molecule, rdkit_mol, donors, tolerance=0.10):
    """Донорные N хотя бы в одном плоском малом цикле (SymmSSSR)."""
    nitrogens = {i for i in donors if molecule[i].specie.symbol == "N"}
    result = set()
    if not nitrogens:
        return result
    for ring in Chem.GetSymmSSSR(rdkit_mol):
        indices = list(ring)
        members = nitrogens.intersection(indices)
        if not members:
            continue
        points = molecule.cart_coords[indices]
        centered = points - points.mean(axis=0)
        _, singular_values, axes = np.linalg.svd(centered, full_matrices=False)
        # Коллинеарные/совпадающие точки не определяют плоскость цикла.
        if len(singular_values) < 2 or singular_values[1] < 1e-8:
            continue
        distances = np.abs(centered @ axes[-1])
        if float(distances.max()) <= tolerance:
            result.update(members)
    return result


def _acyclic_bent_donor_nitrogens(molecule, graph, donors, angle_limit=160.0):
    """Внециклические донорные N с двумя соседями без O и углом <160°."""
    cyclic_atoms = {i for cycle in nx.cycle_basis(graph) for i in cycle}
    result = set()
    for nitrogen in donors:
        if (molecule[nitrogen].specie.symbol != "N" or nitrogen in cyclic_atoms
                or graph.degree(nitrogen) != 2):
            continue
        if any(molecule[i].specie.symbol == "O" for i in graph[nitrogen]):
            continue
        _, angle = _donor_geometry(molecule, graph, nitrogen)
        # Строгая граница; не принимаем шум округления 160° за угол <160°.
        if angle is not None and angle < angle_limit and not np.isclose(angle, angle_limit, atol=1e-9, rtol=0):
            result.add(nitrogen)
    return result


def _infer_donor_charges(molecule, graph, donors, initial_charges):
    charges = dict(initial_charges)
    donor_geometry = {}
    groups = _carboxyl_groups(molecule, graph)
    sulfur_groups = _thiocarbamate_groups(molecule, graph)
    terminal_sulfurs = _terminal_donor_sulfurs(molecule, graph, donors, sulfur_groups)
    terminal_seleniums = _terminal_donor_seleniums(molecule, graph, donors)
    terminal_oxygens = _terminal_donor_oxygens(molecule, graph, donors, groups)
    for index in sorted(donors):
        symbol = molecule[index].specie.symbol
        degree = graph.degree(index)
        if symbol in ("C", "Si", "N", "P"):
            kind, angle = _donor_geometry(molecule, graph, index)
            donor_geometry[index] = (kind, angle)
            if symbol in ("C", "Si") and kind == "sp3" and degree == 3:
                charges[index] = -1
            elif symbol == "C" and kind == "sp2" and degree == 2:
                charges[index] = -1
            elif symbol in ("N", "P") and kind == "sp3" and degree == 2:
                charges[index] = -1
        elif index in terminal_oxygens:
            charges[index] = -1
        elif index in terminal_sulfurs:
            charges[index] = -1
        elif index in terminal_seleniums:
            charges[index] = -1
    for _, shorter, longer in groups + sulfur_groups:
        donor_atoms = [i for i in (longer, shorter) if i in donors]
        if donor_atoms:
            # Согласованная целочисленная резонансная запись для пары O или S.
            negative = donor_atoms[0]
            charges[shorter] = -1 if negative == shorter else 0
            charges[longer] = -1 if negative == longer else 0
    # Депротонированный сульфонамидатный N может не быть связан с металлом.
    for _, nitrogen, _ in _sulfonamidate_groups(molecule, graph):
        charges[nitrogen] = -1
    return charges, donor_geometry, groups


def _match_paired_group_resonance(mol, groups, donors, charges):
    """Выбрать эквивалентную резонансную запись с зарядом на нужном O/S."""
    for carbon, shorter, longer in groups:
        if not any(o in donors for o in (shorter, longer)):
            continue
        oxygens = (shorter, longer)
        if sorted(charges.get(i, 0) for i in oxygens) != [-1, 0]:
            continue
        actual_charges = [mol.GetAtomWithIdx(o).GetFormalCharge() for o in oxygens]
        bonds = [mol.GetBondBetweenAtoms(carbon, o) for o in oxygens]
        orders = [bond.GetBondTypeAsDouble() for bond in bonds]
        if sorted(actual_charges) == [-1, 0] and sorted(orders) == [1.0, 2.0]:
            for oxygen, bond in zip(oxygens, bonds):
                charge = charges[oxygen]
                mol.GetAtomWithIdx(oxygen).SetFormalCharge(charge)
                bond.SetBondType(Chem.BondType.SINGLE if charge == -1 else Chem.BondType.DOUBLE)


def _match_sulfonamidate_resonance(mol, charges):
    """Привести R–SO2–N к записи R–S(=O)2–[N-] с сохранением заряда."""
    for nitrogen in mol.GetAtoms():
        n = nitrogen.GetIdx()
        if nitrogen.GetAtomicNum() != 7 or charges.get(n, 0) != -1 or nitrogen.GetDegree() != 2:
            continue
        for sulfur in nitrogen.GetNeighbors():
            if sulfur.GetAtomicNum() != 16 or sulfur.GetDegree() != 4:
                continue
            s = sulfur.GetIdx()
            oxygens = [a for a in sulfur.GetNeighbors()
                       if a.GetAtomicNum() == 8 and a.GetDegree() == 1]
            if len(oxygens) != 2:
                continue
            oxygen_indices = {a.GetIdx() for a in oxygens}
            remaining = [a for a in sulfur.GetNeighbors()
                         if a.GetIdx() != n and a.GetIdx() not in oxygen_indices]
            if len(remaining) != 1 or remaining[0].GetAtomicNum() != 6:
                continue
            if mol.GetBondBetweenAtoms(s, remaining[0].GetIdx()).GetBondTypeAsDouble() != 1:
                continue
            other_n_bonds = [b for b in nitrogen.GetBonds()
                             if b.GetOtherAtomIdx(n) != s]
            if any(b.GetBondTypeAsDouble() != 1 for b in other_n_bonds):
                continue
            # Не отменяем назначенные правилами заряды O или S.
            if any(charges.get(i, 0) != 0 for i in (s, *oxygen_indices)):
                continue
            affected = [nitrogen, sulfur, *oxygens]
            if sum(a.GetFormalCharge() for a in affected) != -1:
                continue
            nitrogen.SetFormalCharge(-1)
            sulfur.SetFormalCharge(0)
            for oxygen in oxygens:
                oxygen.SetFormalCharge(0)
            bonds = [(mol.GetBondBetweenAtoms(s, n), Chem.BondType.SINGLE)]
            bonds.extend((mol.GetBondBetweenAtoms(s, o.GetIdx()), Chem.BondType.DOUBLE)
                         for o in oxygens)
            for bond, kind in bonds:
                if bond.GetBondType() != kind:
                    bond.SetStereo(Chem.BondStereo.STEREONONE)
                    bond.SetBondDir(Chem.BondDir.NONE)
                bond.SetBondType(kind)
                bond.SetIsAromatic(False)


def _match_assigned_resonance(mol, charges, constrained_indices, radical_indices=()):
    """Выбрать эквивалентную резонансную запись с назначенными зарядами."""
    def matches(form):
        return all(form.GetAtomWithIdx(i).GetFormalCharge() == charges[i]
                   for i in constrained_indices)

    if matches(mol):
        return
    for form in Chem.ResonanceMolSupplier(mol):
        if not matches(form):
            continue
        if any(atom.GetNumRadicalElectrons() != int(atom.GetIdx() in radical_indices)
               for atom in form.GetAtoms()):
            continue
        # Копируем только электронную структуру, сохраняя исходные свойства,
        # индексы атомов и конформер. Связность резонансных форм одинакова.
        for atom in form.GetAtoms():
            target = mol.GetAtomWithIdx(atom.GetIdx())
            target.SetFormalCharge(atom.GetFormalCharge())
            target.SetNumRadicalElectrons(atom.GetNumRadicalElectrons())
            target.SetIsAromatic(atom.GetIsAromatic())
        for bond in form.GetBonds():
            target = mol.GetBondBetweenAtoms(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
            if target.GetBondType() != bond.GetBondType():
                target.SetStereo(Chem.BondStereo.STEREONONE)
                target.SetBondDir(Chem.BondDir.NONE)
            target.SetBondType(bond.GetBondType())
            target.SetIsAromatic(bond.GetIsAromatic())
        return


def _newly_charged_nondonor_carbons(mol, donors, assigned_charges):
    return [a.GetIdx() for a in mol.GetAtoms()
            if a.GetAtomicNum() == 6 and a.GetIdx() not in donors
            and a.GetFormalCharge() != 0
            and a.GetFormalCharge() != assigned_charges.get(a.GetIdx(), 0)]


def _annotate_carboxylate_resonance(mol, carboxyls, donors, charges):
    """Записать формальное резонансное усреднение без изменения валентностей."""
    groups = []
    for carbon, shorter, longer in carboxyls:
        oxygens = (shorter, longer)
        if not any(charges.get(o) == -1 for o in oxygens):
            continue
        both_donors = all(o in donors for o in oxygens)
        for oxygen in oxygens:
            atom = mol.GetAtomWithIdx(oxygen)
            bond = mol.GetBondBetweenAtoms(carbon, oxygen)
            charge = -0.5 if both_donors else float(charges.get(oxygen, 0))
            order = 1.5 if both_donors else bond.GetBondTypeAsDouble()
            atom.SetDoubleProp("resonance_charge", charge)
            bond.SetDoubleProp("resonance_bond_order", order)
        groups.append({
            "carbon": carbon, "oxygens": list(oxygens),
            "both_oxygens_donors": both_donors, "group_charge": -1,
        })
    if groups:
        mol.SetProp("carboxylate_resonance_groups", json.dumps(groups))
    return groups


def _cap_radical_carbons(mol, indices):
    """Вспомогательные H только для закрытооболочечного подбора кратностей."""
    editable = Chem.RWMol(mol)
    for index in sorted(indices):
        atom = editable.GetAtomWithIdx(index)
        atom.SetNumRadicalElectrons(0)
        center = np.array(editable.GetConformer().GetAtomPosition(index))
        vectors = [np.array(editable.GetConformer().GetAtomPosition(n.GetIdx())) - center
                   for n in atom.GetNeighbors()]
        unit_vectors = [v / np.linalg.norm(v) for v in vectors if np.linalg.norm(v) > 1e-8]
        direction = -np.sum(unit_vectors, axis=0) if unit_vectors else np.array([1.,0.,0.])
        if np.linalg.norm(direction) < 1e-8:
            direction = next((np.cross(a,b) for a,b in combinations(unit_vectors,2)
                              if np.linalg.norm(np.cross(a,b)) > 1e-8), np.array([0.,0.,1.]))
        position = center + 1.09 * direction / np.linalg.norm(direction)
        hydrogen = Chem.Atom("H")
        hydrogen.SetNoImplicit(True)
        h = editable.AddAtom(hydrogen)
        editable.AddBond(index, h, Chem.BondType.SINGLE)
        editable.GetConformer().SetAtomPosition(h, position.tolist())
    return editable.GetMol()


def _uncap_radical_carbons(mol, original_count, indices):
    editable = Chem.RWMol(mol)
    for index in reversed(range(original_count, editable.GetNumAtoms())):
        editable.RemoveAtom(index)
    result = editable.GetMol()
    for index in indices:
        atom = result.GetAtomWithIdx(index)
        atom.SetFormalCharge(0)
        atom.SetNumRadicalElectrons(1)
        atom.SetNoImplicit(True)
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    return result


def _normalization_result(
    result, normalized, cif_meta, original_atom_count, donors, stage,
    attempts, charge_history, failures, target_charge, error,
    radical_carbons=(), carbon_charge_correction_order=(),
):
    """Единый формат свойств результата для обоих режимов фрагментации."""
    for atom in result.GetAtoms():
        atom.SetIntProp("formal_charge", atom.GetFormalCharge())
        atom.SetIntProp("num_radical_electrons", atom.GetNumRadicalElectrons())
        for key in _RADICAL_KEYS:
            if atom.HasProp(key):
                atom.SetIntProp(key, atom.GetNumRadicalElectrons())
    for key, value in cif_meta.items():
        _set_property(result, str(key), value)
    result.SetBoolProp("normalization_status", normalized)
    result.SetProp("normalization_stage", stage if normalized else "unnormalized")
    result.SetProp("normalization_attempts", json.dumps(attempts))
    result.SetProp("normalization_charge_history", json.dumps(charge_history))
    result.SetProp("carbon_charge_correction_atoms", json.dumps(sorted(carbon_charge_correction_order)))
    result.SetProp("carbon_charge_correction_order", json.dumps(list(carbon_charge_correction_order)))
    if failures:
        result.SetProp("normalization_failures", json.dumps(failures, ensure_ascii=False))
    result.SetIntProp("target_charge", target_charge)
    result.SetIntProp("added_hydrogen_count", result.GetNumAtoms() - original_atom_count)
    result.SetProp("radical_carbon_indices", json.dumps(sorted(radical_carbons)))
    result.SetIntProp("formal_charge", Chem.GetFormalCharge(result))
    result.SetIntProp("donor_charge", sum(result.GetAtomWithIdx(i).GetFormalCharge() for i in donors))
    if error is not None:
        result.SetProp("normalization_error", error)
    return result, normalized


def _assemble_complex(base, components, metal_charges, metals):
    """Перенести кратности лигандов и восстановить целый комплекс."""
    editable = Chem.RWMol(base)
    positions = [tuple(position) for position in base.GetConformer().GetPositions()]
    for bond in list(base.GetBonds()):
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if (start in metals) != (end in metals):
            donor, metal = (end, start) if start in metals else (start, end)
            editable.RemoveBond(start, end)
            editable.AddBond(donor, metal, Chem.BondType.DATIVE)
    for component, original_indices in components:
        mapping = list(original_indices)
        for atom in list(component.GetAtoms())[len(original_indices):]:
            mapping.append(editable.AddAtom(Chem.Atom(atom)))
            positions.append(tuple(component.GetConformer().GetAtomPosition(atom.GetIdx())))
        for atom in component.GetAtoms():
            target = editable.GetAtomWithIdx(mapping[atom.GetIdx()])
            target.SetFormalCharge(atom.GetFormalCharge())
            target.SetNumRadicalElectrons(atom.GetNumRadicalElectrons())
            target.SetIsAromatic(atom.GetIsAromatic())
            target.SetChiralTag(atom.GetChiralTag())
        for bond in component.GetBonds():
            start, end = mapping[bond.GetBeginAtomIdx()], mapping[bond.GetEndAtomIdx()]
            target = editable.GetBondBetweenAtoms(start, end)
            if target is None:
                editable.AddBond(start, end, bond.GetBondType())
                target = editable.GetBondBetweenAtoms(start, end)
            target.SetBondType(bond.GetBondType())
            target.SetIsAromatic(bond.GetIsAromatic())
            target.SetBondDir(bond.GetBondDir())
            stereo_atoms = list(bond.GetStereoAtoms())
            if stereo_atoms:
                target.SetStereoAtoms(*(mapping[i] for i in stereo_atoms))
            target.SetStereo(bond.GetStereo())
    for index, charge in metal_charges.items():
        atom = editable.GetAtomWithIdx(index)
        atom.SetFormalCharge(charge)
        atom.SetIntProp("assigned_formal_charge", charge)
        atom.SetIntProp("inferred_oxidation_state", charge)
    result = editable.GetMol()
    result.RemoveAllConformers()
    conformer = Chem.Conformer(len(positions))
    conformer.Set3D(True)
    for i, position in enumerate(positions):
        conformer.SetAtomPosition(i, position)
    result.AddConformer(conformer)
    Chem.SanitizeMol(result)
    return result


def _complex_charge_search(base, cif_meta, donors, metals):
    """Нормализовать лиганды и подобрать типичные заряды центров металлов."""
    stripped = Chem.RWMol(base)
    for index in sorted(metals, reverse=True):
        stripped.RemoveAtom(index)
    original_indices = [i for i in range(base.GetNumAtoms()) if i not in metals]
    component_indices = []
    fragments = Chem.GetMolFrags(stripped.GetMol(), asMols=True, sanitizeFrags=False,
                                fragsMolAtomMapping=component_indices)
    # Динамическое программирование сохраняет одно назначение на каждую
    # достижимую сумму зарядов, без произведения всех сочетаний металлов.
    assignments = {0: {}}
    for index in sorted(metals):
        atom = base.GetAtomWithIdx(index)
        if atom.HasProp("formal_charge"):
            states = (atom.GetIntProp("formal_charge"),)
        else:
            element = Element(atom.GetSymbol())
            # common_oxidation_states для Cu содержит только +2.
            # Табличные ICSD-состояния дополняют его, в том числе Cu(+1).
            states = tuple(dict.fromkeys(int(q) for q in (
                *element.common_oxidation_states, *element.icsd_oxidation_states,
            )))
            if not states:
                states = (0,)
        extended = {}
        for total, charges in assignments.items():
            for charge in states:
                extended.setdefault(total+charge, {**charges, index: charge})
        assignments = extended
    attempts, charge_history, failures = [], [], []
    target_charge = 0
    error = None
    for with_hydrogens in (False, True):
        components = []
        ligand_charge = 0
        component_error = None
        added_hydrogens = False
        for fragment, local_indices in zip(fragments, component_indices):
            normalized, ok = _molecule_charge_search(
                fragment, {}, set(), allow_hydrogens=with_hydrogens,
            )
            if not ok:
                component_error = normalized.GetProp("normalization_error")
                break
            indices = [original_indices[i] for i in local_indices]
            components.append((normalized, indices))
            ligand_charge += Chem.GetFormalCharge(normalized)
            added_hydrogens |= normalized.GetNumAtoms() > fragment.GetNumAtoms()
        stage = "determine_bond_orders_complex"
        if added_hydrogens:
            stage += "_with_hydrogens"
        for target_charge in (0, -1, 1, -2, 2, -3, 3, -4, 4):
            attempts.append(stage)
            charge_history.append(target_charge)
            try:
                if component_error is not None:
                    raise ValueError(f"Не нормализован органический компонент: {component_error}")
                metal_charges = assignments.get(target_charge-ligand_charge)
                if metal_charges is None:
                    raise ValueError("Нет подходящего сочетания типичных степеней окисления металлов")
                candidate = _assemble_complex(base, components, metal_charges, metals)
                if Chem.GetFormalCharge(candidate) != target_charge:
                    raise ValueError("Не сохранён суммарный заряд комплекса")
                if any(atom.GetNumRadicalElectrons() for atom in candidate.GetAtoms()):
                    raise ValueError("После сборки комплекса появились радикалы")
                return _normalization_result(
                    candidate, True, cif_meta, base.GetNumAtoms(), donors, stage,
                    attempts, charge_history, failures, target_charge, None,
                )
            except (ValueError, RuntimeError, IndexError) as exc:
                error = str(exc)
                failures.append({"stage": stage, "charge": target_charge, "error": error})
    return _normalization_result(
        Chem.Mol(base), False, cif_meta, base.GetNumAtoms(), donors, "unnormalized",
        attempts, charge_history, failures, target_charge, error,
    )


def _molecule_charge_search(base, cif_meta, donors, *, allow_hydrogens=True):
    """Перебрать заряды сначала без H, затем с восстановлением H."""
    metals = {atom.GetIdx() for atom in base.GetAtoms() if Element(atom.GetSymbol()).is_metal}
    if metals:
        return _complex_charge_search(base, cif_meta, donors, metals)
    charge_sequence = (0, -1, 1, -2, 2, -3, 3, -4, 4)
    original_count = base.GetNumAtoms()
    original_edges = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))
                      for b in base.GetBonds()}
    attempts, charge_history, failures = [], [], []
    target_charge = 0
    error = None
    for with_hydrogens in ((False, True) if allow_hydrogens else (False,)):
        stage = "determine_bond_orders_molecule"
        template = base
        if with_hydrogens:
            stage += "_with_hydrogens"
            try:
                template = _with_missing_hydrogens(
                    base, {i: 0 for i in range(original_count)}, set(),
                )
            except (ValueError, RuntimeError, IndexError) as exc:
                error = str(exc)
                failures.append({"stage": "prepare_missing_hydrogens", "charge": 0, "error": error})
                break
        for target_charge in charge_sequence:
            attempts.append(stage)
            charge_history.append(target_charge)
            candidate = Chem.Mol(template)
            try:
                rdDetermineBonds.DetermineBondOrders(
                    candidate, charge=target_charge, allowChargedFragments=True,
                    embedChiral=True,
                )
                Chem.SanitizeMol(candidate)
                if Chem.GetFormalCharge(candidate) != target_charge:
                    raise ValueError("Не сохранён рассчитанный суммарный заряд")
                if any(atom.GetNumRadicalElectrons() for atom in candidate.GetAtoms()):
                    raise ValueError("После определения кратностей появились радикалы")
                edges = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))
                         for b in candidate.GetBonds()
                         if max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) < original_count}
                extra_atoms_valid = all(
                    atom.GetAtomicNum() == 1 and atom.GetDegree() == 1
                    and atom.GetNeighbors()[0].GetIdx() < original_count
                    for atom in list(candidate.GetAtoms())[original_count:]
                )
                if candidate.GetNumAtoms() < original_count or edges != original_edges or not extra_atoms_valid:
                    raise ValueError("При определении кратностей изменилась исходная связность")
                return _normalization_result(
                    candidate, True, cif_meta, original_count, donors, stage,
                    attempts, charge_history, failures, target_charge, None,
                )
            except (ValueError, RuntimeError, IndexError) as exc:
                error = str(exc)
                failures.append({"stage": stage, "charge": target_charge, "error": error})
    return _normalization_result(
        Chem.Mol(base), False, cif_meta, original_count, donors, "unnormalized",
        attempts, charge_history, failures, target_charge, error,
    )


def graph_to_mol(mol_graph: MoleculeGraph, cif_meta: dict, fragment_type: str = "coord") -> tuple[Chem.Mol, bool]:
    """Определить кратности связей и вернуть (RDKit Mol, bool).

    При fragment_type="coord" используются описанные ниже донорные правила.
    В остальных режимах металлсодержащий граф обрабатывается по органическим
    компонентам с последующим восстановлением целого комплекса. Связи
    неметалл–металл становятся DATIVE, направленными к металлу. Сохраняются
    все исходные атомы и их индексы. Явные формальные заряды металлов
    учитываются; иначе используются common/ICSD-степени окисления pymatgen.
    При нескольких допустимых назначениях выбирается первое в порядке
    таблицы для первого допустимого суммарного заряда.
    Иначе независимо от доноров перебираются заряды 0,-1,+1,-2,+2,-3,+3,-4,+4.
    Сначала используются исходные атомы, затем геометрически достраиваются
    недостающие H и повторяется тот же перебор. Каждая попытка работает на
    новой копии с одинарными связями. При первом корректном результате
    перебор прекращается. При полном отказе возвращается исходная связность.
    Формат свойств и диагностики одинаков в обоих режимах.

    Все входные кратности сбрасываются до SINGLE, радикальные электроны —
    до нуля. Координаты, индексы, исходная связность,
    атомные свойства и cif_meta сохраняются; списки/словари хранятся как JSON.

    Донор определяется по непустым metal_contacts либо одному из свойств
    vol_pvd, face_area, solid_angel, dist. Для доноров C/Si/N/P минимальный угол
    <115° означает sp3, 115–150° — sp2, >=150° — sp; при числе соседей <2
    гибридизация неизвестна. C/Si(sp3) с тремя соседями, C(sp2) с двумя
    и N/P(sp3) с двумя получают −1. Для Si(sp2) заряд не назначается.
    Концевой донорный O получает −1, кроме O нитрата (N с тремя O), сульфата
    (S с четырьмя O) и отдельно обрабатываемых карбоксилатов.
    Для группы S–C(–N)–S с двумя концевыми S: если донорны оба S,
    −1 получает S с более длинной C–S; при одном доноре — именно он.
    Второй S остаётся нейтральным. Вне этой группы концевой донорный S
    также получает −1. При равных длинах выбирается больший индекс S.
    Концевой донорный Se вне селената SeO4 получает −1. После ошибок
    его заряд снимается; для нескольких Se затем накопительно возвращается
    −1 по одному Se в порядке индексов, аналогично перебору O/S.

    Карбоксилат: C с двумя концевыми O и третьим соседом C/H. При одном
    донорном O заряд −1 ставится ему; при двух — O с более длинной C–O.
    Для равных расстояний используется больший индекс O. Полуторные порядки
    и заряды −0.5 для двух донорных O сохраняются только в свойствах
    resonance_bond_order/resonance_charge, в нормализованном Mol.

    Явные целочисленные formal_charge из свойств атомов используются как
    исходные заряды; при отсутствии — 0. Степени окисления не используются.
    Целевой заряд равен сумме всех назначенных атомных зарядов.
    Вызывается DetermineBondOrders(charge=..., allowChargedFragments=True).
    После ошибки DetermineBondOrders первым дополнительным условием служит
    донорный концевой N группы N–C–O или N–C–S (C имеет ровно два соседа,
    O/S также концевой): ему назначается −1 и выполняется новая попытка.
    Новые заряды N сохраняются при последующих попытках изменения зарядов O.
    Следующее дополнительное условие после ошибки — снятие зарядов с донорных
    N плоских циклов. Для циклов SymmSSSR строится плоскость методом SVD;
    максимальное отклонение атомов цикла должно быть <=0.10 Å. Заряды таких
    N сбрасываются в 0 один раз; затем повторяется DetermineBondOrders
    с пересчитанным зарядом, одинарными связями и без радикалов.
    После ошибки донорные N вне любых циклов, с ровно двумя соседями,
    среди которых нет O, и углом сосед–N–сосед <160° получают −1.
    Если попытка с зарядами −1 на всех таких N неуспешна и N несколько,
    их прежние заряды восстанавливаются, затем −1 назначается накопительно
    по одному N в порядке индексов. При первом успехе перебор останавливается.
    Это позволяет восстановить моноанион с сопряжённой системой N–C–C–C–N,
    не навязывая ему суммарный заряд −2. Выбранные заряды сохраняются далее.
    Следующее условие после ошибки — атомы B с четырьмя соседями
    (валентность 4 при SINGLE-связях): им назначается −1 независимо
    от донорных свойств и выполняется повторная попытка. Заряд B затем
    сохраняется при последующих изменениях зарядов других атомов.
    У рабочей копии перед вызовом обнуляются атомные формальные заряды:
    старые версии RDKit иначе могут отвергать эквивалентные резонансные
    записи. Назначенные заряды сохраняются отдельно; после вызова выбирается
    резонансная форма с нужными атомными зарядами и проверяются ограничения.
    Если именно DetermineBondOrders выбрасывает исключение, назначенные
    заряды концевых донорных O вне карбоксилатных/нитратных/сульфатных групп
    снимаются. Связи снова SINGLE, радикалы обнулены, заряд пересчитан;
    выполняется повторная попытка. Если она неудачна и подходящих O больше
    одного, на них накопительно возвращается −1 по одному в порядке индексов.
    После каждого добавления кратности определяются заново с новым зарядом;
    при первом успехе перебор останавливается. Заряды остальных атомов
    сохраняются. Это последовательность, а не полный перебор сочетаний O.
    После исчерпания попыток с O аналогично снимаются заряды концевых
    донорных S вне группы S–C(–N)–S. Если не помогло и таких S несколько,
    −1 возвращается накопительно по одному S в порядке индексов.
    После каждой смены зарядов связи снова SINGLE, радикалы обнулены,
    суммарный заряд пересчитан. При первом успехе перебор останавливается.
    После неудачных зарядовых попыток отрицательно заряженные донорные C
    нейтрализуются и получают по одному неспаренному электрону. Для подбора
    кратностей они временно дополняются вспомогательными H; H удаляются
    до проверки/возврата. Итоговые атомы и связность остаются исходными.
    Если DetermineBondOrders ошибается и на радикальной попытке C,
    назначенные на этом этапе радикалы C снимаются. Выполняется ещё одна
    закрытооболочечная попытка с тем же суммарным зарядом, без вспомогательных
    H, с исходной связностью и одинарными связями.
    После вызова проверяются заряд, радикалы только на выбранных C, связность
    и сохранение назначенных ненулевых зарядов, включая донорные.
    Допустимая карбоксилатная резонансная запись приводится к выбранным O.
    Сульфонамидат R–SO2–N с назначенным N(−1) приводится к записи
    R–S(=O)2–[N−], если заряд группы сохраняется и O/S не имеют других
    назначенных зарядов. Это устраняет выбор RDKit S≡N+ с двумя O−.
    Группа R–SO2–N обрабатывается и без донорных атомов: если у N ровно
    два явно заданных соседа, N назначается −1 до расчёта общего заряда.
    Нейтральный сульфонамидный N с тремя соседями не изменяется.
    После успешного подбора проверяются новые заряды на недонорных C.
    Если они появились и есть концевые донорные O/S, их назначенные заряды
    обнуляются и модель пересчитывается. Здесь рассматриваются все такие
    O/S, включая атомы специальных групп. При неудаче дополнительно
    обнуляются заряды всех донорных N и молекула пересчитывается.
    Затем, если модель всё ещё неуспешна и доноров O/S/N несколько,
    −1 возвращается накопительно: сначала концевые O, затем концевые S,
    затем все донорные N; внутри каждой группы — по индексам атомов.
    Каждая модель повторно проверяется; новых зарядов на недонорных C
    не допускается. Явно назначенные ранее заряды C не считаются новыми.
    Без подходящих O/S дополнительное условие не меняет результат.

    При ошибке DetermineBondOrders "Final molecular charge does not match input"
    после исчерпания зарядовых попыток выполняется дополнительная попытка
    с явными H на недонорных атомах C/N/O без явно связанных H.
    Число H оценивается по геометрической гипотезе кратностей и назначенным
    зарядам, затем все связи снова становятся SINGLE и запускается
    DetermineBondOrders с тем же суммарным зарядом. Это эвристика для
    неполных CIF, а не однозначное восстановление химической структуры.
    Добавленные H остаются в результате после исходных атомов и имеют
    свойство added_hydrogen=True; их число — added_hydrogen_count.
    Координаты и свойства исходных атомов сохраняются.

    При неудаче возвращается исходная связность со SINGLE-связями,
    назначенными зарядами и разрешёнными радикалами C, False; причина доступна в
    normalization_error. Входной MoleculeGraph не изменяется.
    """
    if not isinstance(mol_graph, MoleculeGraph):
        raise TypeError("Ожидается MoleculeGraph")
    # Только читаем Molecule; новый объект строится ниже через RDKit.
    # Старый pymatgen может ошибаться в copy() при свойствах лишь у части атомов.
    molecule = mol_graph.molecule
    graph = nx.Graph(mol_graph.graph)
    if not len(molecule) or set(graph) != set(range(len(molecule))):
        raise ValueError("Пустой граф или индексы графа не соответствуют Molecule")
    if list(nx.selfloop_edges(graph)):
        raise ValueError("Молекулярный граф не должен содержать петли")
    if not np.isfinite(molecule.cart_coords).all():
        raise ValueError("Координаты атомов должны быть конечными")
    properties = [{**site.properties, **mol_graph.graph.nodes[i]}
                  for i, site in enumerate(molecule)]
    donors = {i for i, props in enumerate(properties)
              if any(_present(props.get(key)) for key in (*_DONOR_KEYS, "metal_contacts"))}
    initial_charges = {}
    for i, props in enumerate(properties):
        charge = props.get("formal_charge", 0)
        if charge is None:
            charge = 0
        if not isinstance(charge, (int, np.integer)) or isinstance(charge, (bool, np.bool_)):
            raise ValueError(f"formal_charge атома {i} должен быть целым числом")
        initial_charges[i] = int(charge)
    if fragment_type == "coord":
        charges, donor_geometry, groups = _infer_donor_charges(
            molecule, graph, donors, initial_charges
        )
    else:
        charges = {i: 0 for i in range(len(molecule))}
        donor_geometry, groups = {}, []
    paired_groups = groups + _thiocarbamate_groups(molecule, graph)
    editable = Chem.RWMol()
    for i, site in enumerate(molecule):
        atom = Chem.Atom(site.specie.symbol)
        for key, value in properties[i].items():
            _set_property(atom, str(key), value)
        for key in _RADICAL_KEYS:
            if atom.HasProp(key):
                atom.SetIntProp(key, 0)
        atom.SetFormalCharge(charges[i])
        atom.SetIntProp("assigned_formal_charge", charges[i])
        atom.SetNumRadicalElectrons(0)
        atom.SetIntProp("assigned_radical_electrons", 0)
        atom.SetNoImplicit(True)
        if i in donor_geometry:
            kind, angle = donor_geometry[i]
            atom.SetProp("geometry_hybridization", kind)
            if angle is not None:
                atom.SetDoubleProp("minimum_valence_angle", angle)
        editable.AddAtom(atom)
    for a, b in sorted(tuple(sorted(edge)) for edge in graph.edges):
        editable.AddBond(a, b, Chem.BondType.SINGLE)
    base = editable.GetMol()
    conformer = Chem.Conformer(len(molecule))
    conformer.Set3D(True)
    for i, coords in enumerate(molecule.cart_coords):
        conformer.SetAtomPosition(i, [float(v) for v in coords])
    base.AddConformer(conformer)
    base.UpdatePropertyCache(strict=False)

    if fragment_type != "coord":
        return _molecule_charge_search(base, cif_meta, donors)

    error = None
    attempts, charge_history, failures = [], [], []
    relaxed = False
    nitrogen_retry_applied = False
    planar_nitrogen_retry_applied = False
    acyclic_nitrogen_retry_applied = False
    acyclic_nitrogen_initial_charges = {}
    restored_acyclic_nitrogen_count = 0
    acyclic_nitrogens = sorted(i for i in _acyclic_bent_donor_nitrogens(molecule, graph, donors)
                              if charges[i] != -1)
    boron_retry_applied = False
    tetravalent_borons = sorted(i for i, site in enumerate(molecule)
                               if site.specie.symbol == "B" and graph.degree(i) == 4
                               and charges[i] != -1)
    planar_nitrogens = sorted(i for i in _planar_ring_donor_nitrogens(molecule, base, donors)
                             if charges[i] != 0)
    cyanate_nitrogens = sorted(i for i in _cyanate_donor_nitrogens(molecule, graph, donors)
                              if charges[i] != -1)
    removable_oxygens = sorted(_terminal_donor_oxygens(molecule, graph, donors, groups))
    removable_sulfurs = sorted(_terminal_donor_sulfurs(molecule, graph, donors, paired_groups))
    sulfur_relaxed = False
    restored_sulfur_count = 0
    removable_seleniums = sorted(_terminal_donor_seleniums(molecule, graph, donors))
    selenium_relaxed = False
    restored_selenium_count = 0
    negative_donor_carbons = sorted(i for i in donors
                                   if molecule[i].specie.symbol == "C" and charges[i] < 0)
    carbon_radical_retry_applied = False
    carbon_neutral_retry_applied = False
    radical_carbons = set()
    restored_count = 0
    carbon_charge_repair_active = False
    carbon_charge_repair_atoms = sorted(i for i in donors
                                       if molecule[i].specie.symbol in ("O", "S")
                                       and graph.degree(i) == 1)
    carbon_charge_repair_nitrogens = sorted(i for i in donors if molecule[i].specie.symbol == "N")
    carbon_charge_repair_order = sorted(
        carbon_charge_repair_atoms + carbon_charge_repair_nitrogens,
        key=lambda i: ({"O":0, "S":1, "N":2}[molecule[i].specie.symbol], i),
    )
    carbon_charge_repair_nitrogens_neutralized = False
    carbon_charge_repair_restored_count = 0
    hydrated_retry = None
    hydrogen_retry_attempted = False
    while True:
        if carbon_charge_repair_active:
            stage = (f"determine_bond_orders_carbon_charge_restore_donor_{carbon_charge_repair_order[carbon_charge_repair_restored_count-1]}"
                     if carbon_charge_repair_restored_count
                     else "determine_bond_orders_carbon_charge_neutral_nitrogens" if carbon_charge_repair_nitrogens_neutralized
                     else "determine_bond_orders_carbon_charge_neutral_donors")
        elif carbon_neutral_retry_applied:
            stage = "determine_bond_orders_neutralized_carbon_radicals"
        elif carbon_radical_retry_applied:
            stage = "determine_bond_orders_carbon_radicals"
        elif restored_selenium_count:
            stage = f"determine_bond_orders_restore_terminal_selenium_{removable_seleniums[restored_selenium_count-1]}"
        elif selenium_relaxed:
            stage = "determine_bond_orders_neutral_terminal_selenium"
        elif restored_sulfur_count:
            stage = f"determine_bond_orders_restore_terminal_sulfur_{removable_sulfurs[restored_sulfur_count-1]}"
        elif sulfur_relaxed:
            stage = "determine_bond_orders_neutral_terminal_sulfur"
        elif restored_count:
            stage = f"determine_bond_orders_restore_terminal_oxygen_{removable_oxygens[restored_count-1]}"
        else:
            stage = ("determine_bond_orders_neutral_terminal_oxygen" if relaxed
                     else "determine_bond_orders_tetravalent_boron" if boron_retry_applied
                     else f"determine_bond_orders_restore_acyclic_nitrogen_{acyclic_nitrogens[restored_acyclic_nitrogen_count-1]}" if restored_acyclic_nitrogen_count
                     else "determine_bond_orders_acyclic_bent_nitrogen" if acyclic_nitrogen_retry_applied
                     else "determine_bond_orders_neutral_planar_ring_nitrogen" if planar_nitrogen_retry_applied
                     else "determine_bond_orders_cyanate_nitrogen" if nitrogen_retry_applied
                     else "determine_bond_orders")
        if hydrated_retry is not None:
            stage += "_with_hydrogens"
        attempts.append(stage)
        target_charge = sum(charges.values())
        charge_history.append(target_charge)
        charge_constraints = {i for i, charge in charges.items() if charge != 0}
        charge_constraints.update(radical_carbons)
        for _, shorter, longer in paired_groups:
            if shorter in donors or longer in donors:
                charge_constraints.update((shorter, longer))
        candidate = Chem.Mol(hydrated_retry if hydrated_retry is not None else base)
        for atom in candidate.GetAtoms():
            atom.SetFormalCharge(0)
        determination_finished = False
        try:
            if radical_carbons:
                candidate = _cap_radical_carbons(candidate, radical_carbons)
            rdDetermineBonds.DetermineBondOrders(
                candidate, charge=target_charge, allowChargedFragments=True,
                embedChiral=True,
            )
            determination_finished = True
            if radical_carbons:
                candidate = _uncap_radical_carbons(candidate, len(molecule), radical_carbons)
            _match_sulfonamidate_resonance(candidate, charges)
            _match_paired_group_resonance(candidate, paired_groups, donors, charges)
            _match_assigned_resonance(candidate, charges, charge_constraints, radical_carbons)
            Chem.SanitizeMol(candidate)
            if Chem.GetFormalCharge(candidate) != target_charge:
                raise ValueError("DetermineBondOrders изменил рассчитанный суммарный заряд")
            new_carbon_charges = _newly_charged_nondonor_carbons(candidate, donors, charges)
            if new_carbon_charges and carbon_charge_repair_atoms:
                raise _NonDonorCarbonChargeError(
                    f"Новые заряды на недонорных C: {new_carbon_charges}"
                )
            for atom in candidate.GetAtoms():
                i = atom.GetIdx()
                if atom.GetNumRadicalElectrons() != int(i in radical_carbons):
                    raise ValueError(f"Неверное число радикальных электронов атома {i}")
                if i in radical_carbons:
                    valence = sum(b.GetBondTypeAsDouble() for b in atom.GetBonds()) + atom.GetNumExplicitHs()
                    if atom.GetFormalCharge() != 0 or not np.isclose(valence, 3):
                        raise ValueError(f"Неверная валентность нейтрального радикального C {i}")
                if i in charge_constraints and atom.GetFormalCharge() != charges[i]:
                    raise ValueError(f"Не сохранён назначенный заряд атома {i}")
            resulting_edges = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))
                               for b in candidate.GetBonds()
                               if max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) < len(molecule)}
            extra_atoms_valid = all(
                a.GetAtomicNum() == 1 and a.GetDegree() == 1
                and a.GetNeighbors()[0].GetIdx() < len(molecule)
                for a in list(candidate.GetAtoms())[len(molecule):]
            )
            if not extra_atoms_valid or resulting_edges != set(tuple(sorted(e)) for e in graph.edges):
                raise ValueError("При определении кратностей изменилась исходная связность")
            result, normalized, error = candidate, True, None
            break
        except (ValueError, RuntimeError, IndexError) as exc:
            error = str(exc)
            failures.append({"stage": stage, "charge": target_charge, "error": error})
            retry = False
            if isinstance(exc, _NonDonorCarbonChargeError) and not carbon_charge_repair_active:
                for donor in carbon_charge_repair_atoms:
                    charges[donor] = 0
                carbon_charge_repair_active = True
                retry = True
            elif carbon_charge_repair_active:
                if not carbon_charge_repair_nitrogens_neutralized and carbon_charge_repair_nitrogens:
                    for nitrogen in carbon_charge_repair_nitrogens:
                        charges[nitrogen] = 0
                    carbon_charge_repair_nitrogens_neutralized = True
                    retry = True
                elif (len(carbon_charge_repair_order) > 1
                        and carbon_charge_repair_restored_count < len(carbon_charge_repair_order)):
                    charges[carbon_charge_repair_order[carbon_charge_repair_restored_count]] = -1
                    carbon_charge_repair_restored_count += 1
                    retry = True
            elif not determination_finished:
                if not nitrogen_retry_applied and cyanate_nitrogens:
                    for nitrogen in cyanate_nitrogens:
                        charges[nitrogen] = -1
                    nitrogen_retry_applied = True
                    retry = True
                elif not planar_nitrogen_retry_applied and planar_nitrogens:
                    for nitrogen in planar_nitrogens:
                        charges[nitrogen] = 0
                    planar_nitrogen_retry_applied = True
                    retry = True
                elif not acyclic_nitrogen_retry_applied and acyclic_nitrogens:
                    acyclic_nitrogen_initial_charges = {i: charges[i] for i in acyclic_nitrogens}
                    for nitrogen in acyclic_nitrogens:
                        charges[nitrogen] = -1
                    acyclic_nitrogen_retry_applied = True
                    retry = True
                elif (acyclic_nitrogen_retry_applied and len(acyclic_nitrogens) > 1
                      and restored_acyclic_nitrogen_count < len(acyclic_nitrogens)):
                    if restored_acyclic_nitrogen_count == 0:
                        charges.update(acyclic_nitrogen_initial_charges)
                    charges[acyclic_nitrogens[restored_acyclic_nitrogen_count]] = -1
                    restored_acyclic_nitrogen_count += 1
                    retry = True
                elif not boron_retry_applied and tetravalent_borons:
                    for boron in tetravalent_borons:
                        charges[boron] = -1
                    boron_retry_applied = True
                    retry = True
                elif not relaxed and removable_oxygens:
                    for oxygen in removable_oxygens:
                        charges[oxygen] = 0
                    relaxed = True
                    retry = True
                elif relaxed and len(removable_oxygens) > 1 and restored_count < len(removable_oxygens):
                    charges[removable_oxygens[restored_count]] = -1
                    restored_count += 1
                    retry = True
                elif not sulfur_relaxed and removable_sulfurs:
                    for sulfur in removable_sulfurs:
                        charges[sulfur] = 0
                    sulfur_relaxed = True
                    retry = True
                elif sulfur_relaxed and len(removable_sulfurs) > 1 and restored_sulfur_count < len(removable_sulfurs):
                    charges[removable_sulfurs[restored_sulfur_count]] = -1
                    restored_sulfur_count += 1
                    retry = True
                elif not selenium_relaxed and removable_seleniums:
                    for selenium in removable_seleniums:
                        charges[selenium] = 0
                    selenium_relaxed = True
                    retry = True
                elif selenium_relaxed and len(removable_seleniums) > 1 and restored_selenium_count < len(removable_seleniums):
                    charges[removable_seleniums[restored_selenium_count]] = -1
                    restored_selenium_count += 1
                    retry = True
                elif not carbon_radical_retry_applied and negative_donor_carbons:
                    for carbon in negative_donor_carbons:
                        charges[carbon] = 0
                    radical_carbons.update(negative_donor_carbons)
                    carbon_radical_retry_applied = True
                    retry = True
                elif carbon_radical_retry_applied and not carbon_neutral_retry_applied and radical_carbons:
                    radical_carbons.clear()
                    carbon_neutral_retry_applied = True
                    retry = True
            if (not retry and not determination_finished and not hydrogen_retry_attempted
                    and not radical_carbons and "Final molecular charge" in str(exc)
                    and "does not match input" in str(exc)):
                hydrogen_retry_attempted = True
                try:
                    hydrated_retry = _with_missing_hydrogens(base, charges, donors)
                    retry = True
                except (ValueError, RuntimeError) as hydrogen_error:
                    failures.append({"stage": "prepare_missing_hydrogens", "charge": target_charge,
                                     "error": str(hydrogen_error)})
            if retry:
                # Копируем исходную связность, а не частично изменённый candidate.
                base = Chem.Mol(base)
                for atom in base.GetAtoms():
                    i = atom.GetIdx()
                    atom.SetFormalCharge(charges[i])
                    atom.SetIntProp("assigned_formal_charge", charges[i])
                    atom.SetNumRadicalElectrons(int(i in radical_carbons))
                    atom.SetIntProp("assigned_radical_electrons", int(i in radical_carbons))
                    atom.SetIsAromatic(False)
                for bond in base.GetBonds():
                    bond.SetBondType(Chem.BondType.SINGLE)
                    bond.SetIsAromatic(False)
                base.UpdatePropertyCache(strict=False)
                continue
            result, normalized = Chem.Mol(base), False
            break

    if normalized:
        _annotate_carboxylate_resonance(result, groups, donors, charges)
    return _normalization_result(
        result, normalized, cif_meta, len(molecule), donors, stage,
        attempts, charge_history, failures, target_charge, error,
        radical_carbons=radical_carbons,
        carbon_charge_correction_order=(carbon_charge_repair_order if carbon_charge_repair_active else ()),
    )
