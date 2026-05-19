from .elements import extract_elements, get_species_element

from pymatgen.analysis.local_env import VoronoiNN


def get_voronoi_polyhedron_angles(structure, metal_index, cutoff=10.0):
    elements = ['N','O','Cl','S','P','C','Se','F','Br','I','Si','B']
    vnn = VoronoiNN(cutoff=cutoff, compute_adj_neighbors=False, tol=0.3)
    nn_info = vnn.get_nn_info(structure, metal_index)
    poly_info = vnn.get_voronoi_polyhedra(structure, metal_index)
    polyelements = [i['site'].label for i in poly_info.values()]
    total_volume = sum(info['volume'] for info in poly_info.values()) if poly_info else 0.0
    neighbor_angles = {}
    for neighbor in nn_info:
        site_index = neighbor['site_index']
        if site_index >= len(structure): continue
        elem = get_species_element(structure[site_index])
        if structure[site_index].label in polyelements and str(elem) in elements:
            angle = neighbor['poly_info']['solid_angle']
            neighbor_angles[site_index] = f"{(angle*100)/(4*3.14)}_{neighbor['poly_info']['face_dist']*2}"
    return neighbor_angles, total_volume