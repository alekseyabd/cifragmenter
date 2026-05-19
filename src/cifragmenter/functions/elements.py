import re

def extract_elements(atom_list):
    return sorted({re.match(r'[A-Za-z]+', atom).group() for atom in atom_list})

def get_species_element(site):
    if hasattr(site, 'species'):
        for el, occ in site.species.items(): return el
    return site.specie.symbol