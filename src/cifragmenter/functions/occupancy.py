from pymatgen.core.structure import Structure, Molecule

def remove_low_occupancy_sites(structure, threshold=0.5):
    filtered = []
    for site in structure.sites:
        occ = list(site.species.as_dict().values())[0]
        if occ >= threshold: filtered.append(site)
    return Structure.from_sites(filtered)