import sys
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.colors import Normalize
import matplotlib.cm as cm
from matplotlib.colorbar import ColorbarBase
import numpy as np
sys.path.append("../../")

from surface_functions import (
    import_surface_from_obj,
    calculate_facet_normals_centers_areas
)

# SWITCH CASE - GRAVEL + SAND

model_path = "../gravel-mud-and-some-dirt/source/model"
max_extent = 3.5
surface_reorient = [[1, 2],[2, 1]]
facets,facet_vertex_normals = import_surface_from_obj(
    model_path = model_path,
    max_extent = max_extent,
    max_z = 0.44,
    rotate = 0.0,
    surface_reorient = surface_reorient,
    povray_viz = False,
)
facets_normals,facets_centers,facet_areas  = calculate_facet_normals_centers_areas(facets = facets,facet_vertex_normals = facet_vertex_normals)


model_path = "../sand_wave"
max_extent = 3.5
surface_reorient = [[1, 2],[2, 1]]
facets,facet_vertex_normals = import_surface_from_obj(
    model_path = model_path,
    max_extent = max_extent,
    max_z = -0.1,
    rotate = -45.0/180.0*np.pi,
    surface_reorient = surface_reorient,
    povray_viz = False,
)
facets_normals_2,facets_centers_2,facet_areas_2  = calculate_facet_normals_centers_areas(facets = facets,facet_vertex_normals = facet_vertex_normals)


all_facets_center = np.concatenate((facets_centers, facets_centers_2),axis=1)
#all_facets_center = all_facets_center /0.8
# Create the scatter plot
fig = plt.figure()
ax = fig.add_subplot(projection='3d')
cm = ax.scatter(all_facets_center[0,:]/0.8, all_facets_center[1,:]/0.8, all_facets_center[2,:]/0.009, c=all_facets_center[2,:]/0.009, marker='o', s=3, vmin=-18,vmax=14)
#ax.set_zlim(-0.5, 0.5)
#ax.set_aspect('equal')
plt.colorbar(cm)
ax.view_init(elev=90, azim=-90)
plt.show()



"""

#DEBRIS CASE
model_path = "../cracked-asphalt-with-gravel-low-poly-free/source/debris asfalto 1"
max_extent = 7.0
surface_reorient = [[1, 2],[2, 1]]
facets,facet_vertex_normals = import_surface_from_obj(
    model_path = model_path,
    max_extent = max_extent,
    max_z = 0.0,
    rotate = 0.0,
    surface_reorient = surface_reorient,
    povray_viz = False,
)
facets_normals,facets_centers,facet_areas  = calculate_facet_normals_centers_areas(facets = facets,facet_vertex_normals = facet_vertex_normals)

facets_centers[2,:] /= 0.009
min_value = np.min(facets_centers[2,:])
print(min_value)
max_value = np.max(facets_centers[2,:])
print(max_value)
norm = Normalize(vmin=min_value, vmax=max_value)
print(norm)
#colormap = cm['viridis']  # Choose a colormap
colormap = matplotlib.colormaps['viridis']


# 2D colormap
fig, ax = plt.subplots(1, 2, figsize=(8, 4))
for i in range(len(facets[0,0,:])):
    x = facets[0,:,i]
    np.append(x,x[0])
    y = facets[1,:,i]
    np.append(y,y[0])
    z = facets[2,:,i]
    np.append(z,z[0])
    fill_color = colormap(norm(facets_centers[2,i]))  # Normalize and map to the colormap
    ax[0].plot(x, y, 'k-', linewidth=0)  # Plot the triangle outline
    ax[0].fill(x, y, color=fill_color)  # Fill the triangle with color
    ax[0].set_aspect('equal')
    ax[0].grid(False)


cbar = ColorbarBase(ax[1], cmap=colormap, norm=norm)
cbar.set_label('Normalized Value')
ax[1].set_title('Colormap')

plt.tight_layout()
plt.show()



# 3D mesh plot
fig = plt.figure()
ax = fig.add_subplot(projection='3d')

for i in range(len(facets[0,0,:])):
    x = facets[0,:,i]
    np.append(x,x[0])
    y = facets[1,:,i]
    np.append(y,y[0])
    z = facets[2,:,i]
    np.append(z,z[0])
    normal_vec = facets_centers[:,i] + 0.3 * facets_normals[:,i]
    ax.plot(x, y, z, 'k-', linewidth=0.5)  # Plot the triangle outline
    #ax.plot([facets_centers[0,i],normal_vec[0]], [facets_centers[1,i],normal_vec[1]], [facets_centers[2,i],normal_vec[2]], 'r-', linewidth=0.5)  # Plot the triangle outline
    ax.set_aspect('equal')
    #ax.grid(False)
    ax.view_init(azim=0, elev=90)

#plt.axis('off')
plt.show()

"""



