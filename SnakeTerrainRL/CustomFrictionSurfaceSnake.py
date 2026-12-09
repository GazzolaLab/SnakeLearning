import numpy as np
import os
from elastica import *
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from mpl_toolkits.mplot3d import proj3d, Axes3D
from matplotlib.tri.triangulation import Triangulation
import matplotlib.image as mpimg

from tqdm import tqdm
from elastica._linalg import (
    _batch_cross,
    _batch_norm,
    _batch_dot,
    _batch_matvec,
)
from typing import Dict, Sequence
from numba import njit

from SnakeRL_postprocessing import (
    plot_snake_velocity,
    plot_video_with_target,
    plot_curvature,
    plot_control_parameters,
)


from CustomFrictionSurface import (
    CustomFrictionalSurfaceGrid,
)

from surface_functions import (
    import_surface_from_obj,
    create_surface_from_parameterization,
)

class CustomSurfaceCase(
    BaseSystemCollection, Constraints, Connections, Forcing, CallBacks, Damping
):
    pass

custom_surface_sim = CustomSurfaceCase()
period = 2
max_radius = 1
b_coeff = np.array([3.4e-3, 3.3e-3, 4.2e-3, 2.6e-3, 3.6e-3, 3.5e-3, 1])
final_time = (1 + 0.01) * period
base_length = 0.35
n_elem  = 50
E = 1e6
poisson_ratio = 0.5
shear_modulus = E / (poisson_ratio + 1.0)

save_data = True
povray_viz  = True
current_path = os.getcwd()
save_folder =os.path.join(current_path, "data")
os.makedirs(save_folder, exist_ok=True)



dt = 1e-4
total_steps = int(final_time / dt)
time_step = np.float64(final_time / total_steps)
rendering_fps = 20
step_skip = int(1.0 / (rendering_fps * time_step))

# Rest of the rod parameters and construct rod
base_radius =  base_length * 0.011
base_area = np.pi * base_radius ** 2
I = np.pi / 4 * base_radius ** 4
density = 1000
volume = base_area * base_length
nu = 3e-3


direction = np.array([1.0, 0.0, 0.0])
normal = np.array([0.0, 1.0, 0.0])
binormal = np.cross(direction,normal)
start = np.array([-0.5, -1 , 0])

volume = base_area * base_length

snake_rod = CosseratRod.straight_rod(
    n_elem,
    start,
    direction,
    normal,
    base_length,
    base_radius,
    density,
    0.0,  # internal damping constant, deprecated in v0.3.0
    E,
    shear_modulus=shear_modulus,
)

custom_surface_sim.append(snake_rod)

# Add damping
custom_surface_sim.dampen(snake_rod).using(
    AnalyticalLinearDamper,
    damping_constant=nu,
    time_step=dt,
)




# Add point torque on the rod    
gravitational_acc = -9.80665
custom_surface_sim.add_forcing_to(snake_rod).using(
        GravityForces, acc_gravity=gravitational_acc*binormal)

snake_direction = binormal #+ direction
snake_direction /= np.linalg.norm(snake_direction)

# Add muscle torques
wave_length = b_coeff[-1]
custom_surface_sim.add_forcing_to(snake_rod).using(
    MuscleTorques,
    base_length=base_length,
    b_coeff=b_coeff[:-1],
    period=period,
    wave_number=2.0 * np.pi / (wave_length),
    phase_shift=0.0,
    rest_lengths=snake_rod.rest_lengths,
    ramp_up_time=period,
    direction=snake_direction,
    with_spline=True,
)

# #### Custom Surface
# np.random.seed(seed=2)
# n_angles = 360
# n_radii = 16
# radii = np.linspace(0.125, max_radius, n_radii)
# angles = np.linspace(0, 2*np.pi, n_angles, endpoint=False)
# angles = np.repeat(angles[..., np.newaxis], n_radii, axis=1)

# ## square surface
# # xv = np.linspace(-max_radius,max_radius,200),#
# # yv = np.linspace(-max_radius,max_radius,200)#
# # x, y = np.meshgrid(xv, yv, indexing='ij')
# # x = x.flatten()
# # y = y.flatten()

# #circular surface
# x = np.append(0, (radii*np.cos(angles)).flatten())
# y = np.append(0, (radii*np.sin(angles)).flatten())

# z = (1*(1-np.exp(-((x/1.3)**2+y**2)/3))  + np.sin(-x*y/4)/10) + np.random.normal(0,0.01,size=x.shape)*(x**2+y**2)/max_radius

# for i in range(10):
#     x_c = (np.random.random()-0.5)*2
#     y_c = (np.random.random()-0.5)*2
#     while np.abs(x_c)>0.9:
#         x_c = (np.random.random()-0.5)
#     while np.abs(y_c)>0.9:
#         y_c = (np.random.random()-0.5)
#     height = np.minimum(np.random.random(),0.15)
#     width = np.random.random()/10
#     rock = height*(np.exp(-((x-x_c)**2+(y-y_c)**2)/width))
#     z += rock

# def color_map(facet_center):
#     z = facet_center[2]
#     return plt.cm.copper(z)

# facets = create_surface_from_parameterization(x,y,z,color_map,povray_viz)


povray_viz  = False

# select obj 
model_path = "3D_models/obj/Mars1"
max_extent = 5.0
surface_reorient = [[1, 2],[2, 1]]
facets,facet_vertex_normals = import_surface_from_obj(
    model_path = model_path,
    max_extent = max_extent,
    max_z = 0.0,
    surface_reorient = surface_reorient,
    povray_viz = povray_viz,
)

# set to True if you have a grid already made using surface_import_and_grid.py
import_grid = True
# create grid
grid_size = np.sqrt((2*base_radius)**2+(base_length/n_elem)**2)#max(2*base_radius,base_length/n_elem)
if not import_grid:
    facets_grid = surface_grid(facets,grid_size)
else:
    filename = model_path+"/grid_1_"+str(max_extent)+".dat"
    with open(filename, "rb") as fptr:
        facets_grid = pickle.load(fptr)

    assert facets_grid["grid_size"] == grid_size, "imported grid has different grid size than for the current snake"
    #assert facets_grid["model_path"] == model_path, "imported grid is for a different model"
    assert facets_grid["max_extent"] == max_extent, "imported grid is for a different extent"
    assert facets_grid["surface_reorient"] == [[1, 2],[2, 1]], "imported grid is for a different surface orientation"


custom_surface_sim.add_forcing_to(self.shearable_rod).using(
    CustomFrictionalSurfaceGrid,
    k=5e0,
    nu=1e-2,
    facets=facets,
    facet_vertex_normals = facet_vertex_normals,
    facets_grid=facets_grid,
    grid_size=grid_size,
    slip_velocity_tol=slip_velocity_tol,
    static_mu_array=static_mu_array,
    kinetic_mu_array=kinetic_mu_array,
    gamma = 0.1,
)      

# Add callback functions for plotting position of the rod later on
class RodCallBack(CallBackBaseClass):
    """ """

    def __init__(self, step_skip: int, callback_params: dict):
        CallBackBaseClass.__init__(self)
        self.every = step_skip
        self.callback_params = callback_params

    def make_callback(self, system, time, current_step: int):
        if current_step % self.every == 0:
            self.callback_params["time"].append(time)
            self.callback_params["step"].append(current_step)
            self.callback_params["position"].append(system.position_collection.copy())
            self.callback_params["radius"].append(system.radius.copy())
            self.callback_params["com"].append(system.compute_position_center_of_mass())
            self.callback_params["com_velocity"].append(
                system.compute_velocity_center_of_mass()
            )

            total_energy = (
                system.compute_translational_energy()
                + system.compute_rotational_energy()
                + system.compute_bending_energy()
                + system.compute_shear_energy()
            )
            self.callback_params["total_energy"].append(total_energy)
            self.callback_params["directors"].append(system.director_collection.copy())
            self.callback_params["internal_force"].append(system.internal_forces.copy())
            self.callback_params["external_force"].append(system.external_forces.copy())


            return


post_processing_dict = defaultdict(list)  # list which collected data will be append
# set the diagnostics for rod and collect data
custom_surface_sim.collect_diagnostics(snake_rod).using(
    RodCallBack,
    step_skip=step_skip,
    callback_params=post_processing_dict,
)

# finalize simulation
custom_surface_sim.finalize()



# Run the simulation
time_stepper = PositionVerlet()
integrate(time_stepper, custom_surface_sim, final_time, total_steps)
post_processing_dict_list = [post_processing_dict]

# plotting the videos
filename_video = "snake.mp4"


plot_video_with_target(
    rods_history = post_processing_dict_list,
    video_name=filename_video,
    fps=rendering_fps,
    step=1,
    vis3D=False,
    vis2D=True,
    x_limits=[-3, 3],
    y_limits=[-3, 3],
    z_limits=[-5, 0],
)

if povray_viz:
    import pickle
    filename = "data/snake.dat"
    if os.path.exists(filename):
        os.remove(filename)
    file = open(filename, "wb")
    pickle.dump(post_processing_dict, file)
    file.close()




if save_data:
    # Save data as npz file
    time = np.array(post_processing_dict_list[0]["time"])


    snake_position_history = np.zeros(
        (1, time.shape[0], 3, n_elem + 1)
    )
    snake_radius_history = np.zeros((1, time.shape[0], n_elem))

    snake_position_history[0, :, :, :] = np.array(post_processing_dict_list[0]["position"])
    snake_radius_history[0, :, :] = np.array(post_processing_dict_list[0]["radius"])



    np.savez(
        os.path.join(save_folder, "snake_custom_surface.npz"),
        time=time,
        snake_position_history=snake_position_history,
        snake_radius_history=snake_radius_history,
    )
