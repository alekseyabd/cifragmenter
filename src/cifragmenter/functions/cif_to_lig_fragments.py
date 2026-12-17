"""Выделение лигандов с геометрическими характеристиками металл–донор."""

from collections import Counter, deque
from os import PathLike

import networkx as nx
import numpy as np
from pymatgen.analysis.graphs import MoleculeGraph
from pymatgen.analysis.local_env import JmolNN, VoronoiNN
from pymatgen.core import Molecule
from pymatgen.io.cif import CifParser

from .cif_to_mol_fragments import PeriodicNetworkError, _symmetry_orbits


def _site_image(structure, coords, species):
    matches = [
        neighbor for neighbor in structure.get_sites_in_sphere(coords, 1e-3)
        if neighbor.species == species
    ]
    if len(matches) != 1:
        raise ValueError("Неоднозначное отображение атома в исходную ячейку")
    neighbor = matches[0]
    image = np.rint(neighbor.frac_coords - structure[neighbor.index].frac_coords)
    return int(neighbor.index), image.astype(int)


def cif_to_lig_fragments(
    cif_path: str | PathLike[str],
    *,
    bond_tolerance: float = 0.45,
    voronoi_cutoff: float = 13.0,
) -> list[MoleculeGraph]:
    """Вернуть кристаллографически независимые лиганды с донорными свойствами.

    Химические связи приближённо определяются JmolNN (допуск в Å).
    ПВД строится по всем окружающим атомам через VoronoiNN. Только
    неметаллические химические соседи с общей гранью получают свойства:
    vol_pvd (Å³), face_area (Å²), solid_angel (% от 4π), dist (Å),
    coordination_number (КЧ соответствующего металла), metal_element
    (символ химического элемента соответствующего металла).

    Эти свойства — согласованные списки по контактам с металлами;
    у недонорных атомов они пустые. metal_contacts содержит соответствующие
    записи с индексом металла, его орбитой симметрии и относительным образом
    metal_image в базисе исходной ячейки (относительно образа донора).
    ПВД рассчитывается один раз для представителя каждой орбиты металла;
    свойства переносятся на симметричные контакты операциями из CIF.
    КЧ — число всех химических соседей металла по JmolNN до удаления
    металлов, независимо от наличия общей грани ПВД. Периодические образы
    одного узла считаются разными соседями; связи металл–металл учитываются.

    Если исходный периодический граф связный, строится надъячейка 2×2×2.
    В обеих ветвях сохраняется периодичность, поэтому конечные лиганды
    достраиваются независимо от пересечения границ ячейки/надъячейки.
    Металлы удаляются без добавления водородов и определения порядков связей.
    Свободные компоненты без доноров не возвращаются. Без металлов — [].

    Разупорядоченность, частичные заселённости, несколько структур в CIF
    или некорректный ПВД вызывают ValueError. Если после удаления металлов
    остаётся бесконечная компонента с донором — PeriodicNetworkError.
    """
    if not np.isfinite(bond_tolerance) or bond_tolerance < 0:
        raise ValueError("bond_tolerance должен быть конечным и неотрицательным")
    if not np.isfinite(voronoi_cutoff) or voronoi_cutoff <= 0:
        raise ValueError("voronoi_cutoff должен быть конечным и положительным")
    structures = CifParser(cif_path, occupancy_tolerance=6).parse_structures(
        primitive=False, symmetrized=True, on_error="raise"
    )
    if len(structures) != 1:
        raise ValueError("Ожидается ровно одна структура в CIF")
    structure = structures[0]
    if not structure.is_ordered or any(
        not np.isclose(sum(site.species.values()), 1, atol=1e-8, rtol=0)
        for site in structure
    ):
        raise ValueError("Требуется упорядоченная структура с полной заселённостью")

    metals = {i for i, site in enumerate(structure) if site.specie.is_metal}
    if not metals:
        return []
    orbit_of = _symmetry_orbits(structure)
    representatives = sorted({orbit_of[i] for i in metals})
    bonding = JmolNN(tol=bond_tolerance)
    original_graph = bonding.get_bonded_structure(structure)
    voronoi = VoronoiNN(cutoff=voronoi_cutoff, tol=0, compute_adj_neighbors=False)
    contacts: list[dict[tuple, dict]] = [{} for _ in structure]

    for metal in representatives:
        bonded = {
            (int(n["site_index"]), tuple(int(v) for v in n["image"]))
            for n in bonding.get_nn_info(structure, metal)
        }
        facets = voronoi.get_voronoi_polyhedra(structure, metal)
        volume = float(sum(face["volume"] for face in facets.values()))
        total_angle = sum(face["solid_angle"] for face in facets.values())
        if not np.isfinite(volume) or volume <= 0 or not np.isclose(total_angle, 4*np.pi):
            raise ValueError(f"Некорректный замкнутый ПВД металла {metal}")
        for face in facets.values():
            neighbor = face["site"]
            donor, donor_image = _site_image(structure, neighbor.coords, neighbor.species)
            # Общая грань сама по себе НЕ считается химической связью.
            if donor in metals or (donor, tuple(donor_image)) not in bonded:
                continue
            measures = {
                "coordination_number": len(bonded),
                "metal_element": structure[metal].specie.symbol,
                "vol_pvd": volume,
                "face_area": float(face["area"]),
                "solid_angel": float(face["solid_angle"] * 100 / (4*np.pi)),
                "dist": float(np.linalg.norm(neighbor.coords - structure[metal].coords)),
            }
            for operation in structure.spacegroup:
                mapped_metal, metal_image = _site_image(
                    structure,
                    structure.lattice.get_cartesian_coords(
                        operation.operate(structure[metal].frac_coords)
                    ),
                    structure[metal].species,
                )
                mapped_donor, mapped_image = _site_image(
                    structure,
                    structure.lattice.get_cartesian_coords(
                        operation.operate(structure[donor].frac_coords + donor_image)
                    ),
                    structure[donor].species,
                )
                relative_image = tuple(int(v) for v in metal_image - mapped_image)
                key = (mapped_metal, relative_image)
                contacts[mapped_donor][key] = {
                    **measures,
                    "metal_unit_cell_site_index": mapped_metal,
                    "metal_id": mapped_metal,
                    "metal_symmetry_orbit": orbit_of[metal],
                    "metal_image": relative_image,
                }

    if not any(contacts):
        return []

    work = structure.copy()
    work.add_site_property("unit_cell_site_index", list(range(len(structure))))
    if nx.is_weakly_connected(original_graph.graph):
        work.make_supercell([2, 2, 2])
        graph = bonding.get_bonded_structure(work)
    else:
        graph = original_graph
    source = work.site_properties["unit_cell_site_index"]
    nonmetals = {i for i in range(len(work)) if source[i] not in metals}
    ligand_graph = graph.graph.subgraph(nonmetals)
    adjacency = {i: [] for i in nonmetals}
    for start, end, data in ligand_graph.edges(data=True):
        image = np.asarray(data["to_jimage"], dtype=int)
        adjacency[start].append((end, image))
        adjacency[end].append((start, -image))

    fragments = []
    seen = set()
    for component in nx.weakly_connected_components(ligand_graph):
        if not any(contacts[source[i]] for i in component):
            continue
        signature = tuple(sorted(Counter(orbit_of[source[i]] for i in component).items()))
        if signature in seen:
            continue
        root = min(component)
        images = {root: np.zeros(3, dtype=int)}
        queue = deque([root])
        while queue:
            start = queue.popleft()
            for end, shift in adjacency[start]:
                target = images[start] + shift
                if end not in images:
                    images[end] = target
                    queue.append(end)
                elif not np.array_equal(images[end], target):
                    raise PeriodicNetworkError(
                        "После удаления металлов осталась бесконечная компонента с донором"
                    )
        seen.add(signature)
        indices = sorted(component)
        local = {i: j for j, i in enumerate(indices)}
        coords = work.lattice.get_cartesian_coords(
            [work[i].frac_coords + images[i] for i in indices]
        )
        cell_images = np.rint(
            structure.lattice.get_fractional_coords(coords)
            - np.array([structure[source[i]].frac_coords for i in indices])
        ).astype(int)
        records = [
            [dict(record) for _, record in sorted(contacts[source[i]].items())]
            for i in indices
        ]
        properties = {
            key: [structure[source[i]].properties[key] for i in indices]
            for key in structure.site_properties
        }
        properties.update(
            unit_cell_site_index=[source[i] for i in indices],
            cell_image=[tuple(int(v) for v in image) for image in cell_images],
            cif_label=[structure[source[i]].label for i in indices],
            symmetry_orbit=[orbit_of[source[i]] for i in indices],
            metal_contacts=records,
        )
        for key in ("vol_pvd", "face_area", "solid_angel", "dist", "coordination_number", "metal_element", "metal_id"):
            properties[key] = [[record[key] for record in atom] for atom in records]
        molecule = Molecule(
            [work[i].specie for i in indices], coords,
            site_properties=properties, charge_spin_check=False,
        )
        edges = {
            (local[start], local[end]): None
            for start in indices for end, _ in adjacency[start] if start < end
        }
        fragment = MoleculeGraph.from_edges(molecule, edges)
        # Свойства доступны и через Molecule, и непосредственно в графе.
        for i, site in enumerate(molecule):
            fragment.graph.nodes[i].update(site.properties)
        fragments.append(fragment)
    return fragments
