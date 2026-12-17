"""Выделение конечных, кристаллографически независимых молекул из CIF."""

from __future__ import annotations

from collections import Counter, deque
from os import PathLike

import numpy as np
from pymatgen.analysis.graphs import MoleculeGraph
from pymatgen.analysis.local_env import JmolNN
from pymatgen.core import Molecule
from pymatgen.io.cif import CifParser


class PeriodicNetworkError(ValueError):
    """Компонента образует бесконечную периодическую цепь, слой или сетку."""


def _symmetry_orbits(structure) -> dict[int, int]:
    """Получить атомные орбиты применением операций симметрии из CIF."""
    orbit_of: dict[int, int] = {}
    for index, site in enumerate(structure):
        if index in orbit_of:
            continue
        for operation in structure.spacegroup:
            transformed = structure.lattice.get_cartesian_coords(
                operation.operate(site.frac_coords)
            )
            matches = {
                neighbor.index
                for neighbor in structure.get_sites_in_sphere(transformed, 1e-3)
                if neighbor.species == site.species
            }
            if len(matches) != 1:
                raise ValueError(
                    f"Неоднозначное отображение позиции {index} симметрией CIF"
                )
            equivalent = matches.pop()
            if equivalent in orbit_of and orbit_of[equivalent] != index:
                raise ValueError("Несогласованные операции симметрии CIF")
            orbit_of[equivalent] = index
    return orbit_of


def cif_to_mol_fragments(
    cif_path: str | PathLike[str],
    *,
    bond_tolerance: float = 0.45,
) -> list[MoleculeGraph]:
    """Вернуть по одному графу каждой независимой конечной молекулы.

    Симметрия берётся из CIF, а не определяется заново по геометрии.
    Связи определяются геометрическим алгоритмом JmolNN; bond_tolerance
    задаётся в ангстремах. Графы описывают связность, без определения
    порядков связей, формальных зарядов и недостающих атомов водорода.

    Атомы молекул, разрезанных границами ячейки, переносятся в нужные
    периодические образы. У каждой вершины сохраняются свойства
    unit_cell_site_index, cell_image, cif_label и symmetry_orbit.

    Одна связная конечная молекула даёт список длины 1. Химически
    одинаковые молекулы, не связанные симметрией CIF, остаются отдельными.

    Raises:
        ValueError: CIF содержит несколько структур, разупорядоченные
            позиции, частичные заселённости или некорректные данные.
        PeriodicNetworkError: найдена бесконечная периодическая компонента.
            В этом случае частичный результат не возвращается.

    Примечание:
        Геометрическое определение связей зависит от выбранных радиусов
        и допуска, особенно для координационных соединений и металлов.
        Достраиваются только периодические образы имеющихся в CIF атомов.
    """
    if not np.isfinite(bond_tolerance) or bond_tolerance < 0:
        raise ValueError("bond_tolerance должен быть конечным и неотрицательным")

    structures = CifParser(cif_path, occupancy_tolerance=6).parse_structures(
        primitive=False, symmetrized=True, on_error="raise"
    )
    if len(structures) != 1:
        raise ValueError("Ожидается ровно одна структура в CIF")
    structure = structures[0]
    if not structure.is_ordered or any(
        not np.isclose(sum(site.species.values()), 1.0, atol=1e-8, rtol=0)
        for site in structure
    ):
        raise ValueError(
            "Требуется упорядоченная структура с полной заселённостью позиций"
        )

    # Периодический граф: ребро хранит смещение конечного атома в ячейках.
    periodic_graph = JmolNN(tol=bond_tolerance).get_bonded_structure(structure)
    adjacency: list[list[tuple[int, np.ndarray]]] = [
        [] for _ in structure
    ]
    for start, end, data in periodic_graph.graph.edges(data=True):
        image = np.asarray(data["to_jimage"], dtype=int)
        adjacency[start].append((end, image))
        adjacency[end].append((start, -image))

    # Не используем equivalent_indices парсера: некоторые версии pymatgen
    # объединяют там все позиции одинакового элементного состава.
    # Получаем настоящие орбиты явным применением операций из CIF.
    orbit_of = _symmetry_orbits(structure)

    fragments = []
    visited: set[int] = set()
    seen_orbits: set[tuple[tuple[int, int], ...]] = set()
    for root in range(len(structure)):
        if root in visited:
            continue

        images = {root: np.zeros(3, dtype=int)}
        queue = deque([root])
        while queue:
            start = queue.popleft()
            for end, translation in adjacency[start]:
                target_image = images[start] + translation
                if end not in images:
                    images[end] = target_image
                    queue.append(end)
                elif not np.array_equal(images[end], target_image):
                    # Два пути к одному атому дают различные образы:
                    # цикл содержит ненулевую трансляцию решётки.
                    raise PeriodicNetworkError(
                        "Обнаружена бесконечная периодическая компонента "
                        f"(позиции {start}, {end}); конечной молекулы нет"
                    )
        visited.update(images)

        # При симметрично построенной связности отображение любого атома
        # компоненты операцией CIF отображает и всю её связную компоненту.
        # Поэтому атомные орбиты различают независимые молекулы без SMILES
        # и без удаления химически одинаковых независимых экземпляров.
        signature = tuple(sorted(Counter(orbit_of[i] for i in images).items()))
        if signature in seen_orbits:
            continue
        seen_orbits.add(signature)

        indices = sorted(images)
        local_index = {index: local for local, index in enumerate(indices)}
        coords = structure.lattice.get_cartesian_coords(
            [structure[i].frac_coords + images[i] for i in indices]
        )
        properties = {
            name: [structure[i].properties[name] for i in indices]
            for name in structure.site_properties
        }
        properties.update(
            unit_cell_site_index=indices,
            cell_image=[tuple(int(v) for v in images[i]) for i in indices],
            cif_label=[structure[i].label for i in indices],
            symmetry_orbit=[orbit_of[i] for i in indices],
        )
        # CIF обычно не задаёт заряд отдельного фрагмента. Не проверяем
        # электронную чётность: граф может описывать ион или радикал.
        molecule = Molecule(
            [structure[i].specie for i in indices],
            coords,
            site_properties=properties,
            charge_spin_check=False,
        )
        edges = {
            (local_index[start], local_index[end]): None
            for start in indices
            for end, _ in adjacency[start]
            if start < end
        }
        fragments.append(MoleculeGraph.from_edges(molecule, edges))

    # Общий молекулярный граф — дизъюнктное объединение этих компонент.
    # Строить его ещё раз и снова разделять нет необходимости.
    return fragments
