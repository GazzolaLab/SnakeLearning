import numpy as np
from matplotlib import pyplot as plt
import os

from surface_functions import (
    import_surface_from_obj,
    surface_grid,
)

import timeit

# THREE EXAMPLE MESHES USED IN THE PAPER
#model_path = "3D_models/cracked-asphalt-with-gravel-low-poly-free/source/debris asfalto 1"
#model_path = "3D_models/gravel-mud-and-some-dirt/source/model"
model_path = "3D_models/sand_wave"


# collection of snake characteristics 
n_elem_collect = np.array([25,50])
base_length_collect = np.array([0.35,0.8])
base_radius_collect = np.array([0.009,0.009])

# select snake to run
snake_ID = 1

# setting up test params
n_elem = n_elem_collect[snake_ID]
base_length = base_length_collect[snake_ID]
base_radius = base_radius_collect[snake_ID]

max_extent = 3.5
surface_reorient = [[1, 2],[2, 1]]
mesh_rotation = -45.0/180.0*np.pi

facets,vertices_normals = import_surface_from_obj(
    model_path = model_path,
    max_extent = max_extent,
    max_z = -0.1,
    rotate = mesh_rotation, 
    surface_reorient = surface_reorient,
    povray_viz = True,
)


grid_size = np.sqrt((2*base_radius)**2+(base_length/n_elem)**2)                #max(2*base_radius,base_length/n_elem)
print(grid_size)
facets_grid = surface_grid(facets,grid_size)#dict(surface_grid(facets,grid_size))

print('Adding grid info')
facets_grid["grid_size"] = grid_size
facets_grid["model_path"] = model_path
facets_grid["max_extent"] = max_extent
facets_grid["surface_reorient"] = surface_reorient
facets_grid["rotation"] = mesh_rotation


import pickle
filename = model_path+"/grid_"+str(snake_ID)+"_"+str(max_extent)+".dat"
if os.path.exists(filename):
    os.remove(filename)
file = open(filename, "wb")
pickle.dump(facets_grid, file)
file.close()
