""" Rendering Script using POVray

This script reads simulated data file to render POVray animation movie.
The data file should contain dictionary of positions vectors and times.

The script supports multiple camera position where a video is generated
for each camera view.

Notes
-----
    The module requires POVray installed.
"""

import multiprocessing
import os
import sys
from functools import partial
from multiprocessing import Pool

import numpy as np
import pickle as pk
from moviepy.editor import ImageSequenceClip
from scipy import interpolate
from tqdm import tqdm
import argparse


sys.path.append("../../")
from _povmacros import Stages, pyelastica_rod,surface_mesh,render,sphere,plane
parser = argparse.ArgumentParser()
parser.add_argument(
    "--x", type=float, required=True
)
parser.add_argument(
    "--y", type=float, required=True
)
args = parser.parse_args()

# Setup (USER DEFINE)
DATA_PATH = "data_3/snake.dat"  # Path to the simulation data
SAVE_PICKLE = True
MESH_CONTACT_VIZ = False
MESH_CONTACT_DATA_PATH = "data_3/mesh.dat"  # Path to the mesh simulation data
model_path = "3D_models/obj/GravelMud"


# Rendering Configuration (USER DEFINE)
OUTPUT_FILENAME = "pov_snake"
OUTPUT_IMAGES_DIR = "frames"
if os.path.exists(OUTPUT_IMAGES_DIR):
    os.makedirs(OUTPUT_IMAGES_DIR, exist_ok=True)

FPS = 10.00
WIDTH = 1920  # 400
HEIGHT = 1080  # 250
DISPLAY_FRAMES = "Off"  # Display povray images during the rendering. ['On', 'Off']

# Camera/Light Configuration (USER DEFINE)
stages = Stages()
stages.add_camera(
    # Add Top viewpoint
    location=[0.0, 0.0, 40.0],#[12, -2, 30],
    angle=15,
    look_at=[0.0, 0.0, 0.0],
    sky=[-3, 0, 12],
    name="Top",
)
"""
stages.add_camera(
    # Add top viewpoint
    location=[0.0, 0.0, 20],
    angle=30,
    look_at=[0.0, 0.0, 0],
    sky=[-1, 0, 0],
    name="top",
)
"""
stages.add_light(
    # Sun light
    position=[0.0, 0.0, 1000],
    color=[1,1,1],
    camera_id=-1,
)
stages.add_light(
    # Flash light for camera 0
    position=[15.0, 10.5, 15.0],
    color=[0.09, 0.09, 0.1],
    camera_id=0,
)
stages.add_light(
    # Flash light for camera 1
    position=[0.0, 8.0, 5.0],
    color=[0.09, 0.09, 0.1],
    camera_id=1,
)
stage_scripts = stages.generate_scripts()

# Externally Including Files (USER DEFINE)
# If user wants to include other POVray objects such as grid or coordinate axes,
# objects can be defined externally and included separately.
included = ["default.inc"]
# included.append("default_zero_plane.inc")
included.append(model_path+"/surface.inc")
# included.append("BoundaryWall.inc")
# select obj 


# Multiprocessing Configuration (USER DEFINE)
MULTIPROCESSING = True
THREAD_PER_AGENT = 4  # Number of thread use per rendering process.
NUM_AGENT = multiprocessing.cpu_count() // 2  # number of parallel rendering.

# Execute
if __name__ == "__main__":
    # Load Data
    assert os.path.exists(DATA_PATH), "File does not exists"
    try:
        if SAVE_PICKLE:
            with open(DATA_PATH, "rb") as fptr:
                data = pk.load(fptr)
        else:
            # (TODO) add importing npz file format
            raise NotImplementedError("Only pickled data is supported")
        if MESH_CONTACT_VIZ:
            assert os.path.exists(MESH_CONTACT_DATA_PATH), "Mesh Contact File does not exists"
            with open(MESH_CONTACT_DATA_PATH, "rb") as fptr:
                mesh_contact_data = pk.load(fptr)
        
    except OSError as err:
        print("Cannot open the datafile {}".format(DATA_PATH))
        print(str(err))
        raise

    # Convert data to numpy array
    times = np.array(data["time"])  # shape: (timelength)
    xs = np.array(data["position"])  # shape: (timelength, 3, num_element)

    if MESH_CONTACT_VIZ:
        from surface_functions import (
            import_surface_from_obj,
            calculate_facet_normals_centers_areas,
        )
        max_extent = 5.0
        surface_reorient = [[1, 2],[2, 1]]
        facets_1,facet_vertex_normals = import_surface_from_obj(
            model_path = model_path,
            max_extent = max_extent,
            max_z = 0.01, #to avoid rendering issues
            surface_reorient = surface_reorient,
            povray_viz = False,
        )
        facets_2,facet_vertex_normals = import_surface_from_obj(
            model_path = model_path,
            max_extent = max_extent,
            max_z = 0.02, #to avoid rendering issues
            surface_reorient = surface_reorient,
            povray_viz = False,
        )
        facets_normals,facets_centers,facet_areas = calculate_facet_normals_centers_areas(facets = facets_1,facet_vertex_normals = facet_vertex_normals)
        facets_from_grid_idx = mesh_contact_data['facet_idx_array']
        no_penetration_idx = mesh_contact_data['no_penetration_idx']
        no_intersection_idx = mesh_contact_data['no_intersection_idx']


    # Interpolate Data
    # Interpolation step serves two purposes. If simulated frame rate is lower than
    # the video frame rate, the intermediate frames are linearly interpolated to
    # produce smooth video. Otherwise if simulated frame rate is higher than
    # the video frame rate, interpolation reduces the number of frame to reduce
    # the rendering time.
    runtime = times.max()  # Physical run time
    total_frame = int(runtime * FPS)  # Number of frames for the video
    recorded_frame = times.shape[0]  # Number of simulated frames
    times_true = np.linspace(0, runtime, total_frame)  # Adjusted timescale

    xs = interpolate.interp1d(times, xs, axis=0)(times_true)
    times = interpolate.interp1d(times, times, axis=0)(times_true)
    base_radius = np.ones_like(xs[:, 0, :])* 0.009
    #np.arctan(np.arange(0,51,1)*np.ones_like(xs[:, 0, :])/4)/np.arctan(51/4) * 0.009 #snake radial profile to distinguish tail from head
    # Rendering
    # For each frame, a 'pov' script file is generated in OUTPUT_IMAGE_DIR directory.
    batch = []
    for view_name in stage_scripts.keys():  # Make Directory
        output_path = os.path.join(OUTPUT_IMAGES_DIR, view_name)
        os.makedirs(output_path, exist_ok=True)
    for frame_number in tqdm(range(total_frame), desc="Scripting"):
        for view_name, stage_script in stage_scripts.items():
            output_path = os.path.join(OUTPUT_IMAGES_DIR, view_name)

            # Colect povray scripts
            script = []
            script.extend(['#include "{}"'.format(s) for s in included])
            script.append(stage_script)

            # If the data contains multiple rod, this part can be modified to include
            # multiple rods.
            rod_object = pyelastica_rod(
                x=xs[frame_number],
                r=base_radius[frame_number],
                color="rgb<20/255,14/255,14/255>",
            )
            script.append(rod_object)
            
            target = sphere(x=np.array([args.x,args.y,0.0]),r=0.1,color="rgb<1.0,0.0,0.0>")
            script.append(target)
            
            if MESH_CONTACT_VIZ:
                current_grid_idx = facets_from_grid_idx[frame_number]
                non_interacting_idx = np.zeros_like(current_grid_idx)
                non_interacting_idx[no_penetration_idx[frame_number]] = 1 #add ones that are not penetrating with the snake
                non_interacting_idx[no_intersection_idx[frame_number]] = 1 #add ones that are not intersecting with the snake
                # non_interacting_facets = facets_1[:,:,current_grid_idx[np.where(non_interacting_idx>0)[0]]]
                pattern_idx = (facets_centers[2,:]<-0.89)
                non_interacting_facets = facets_1[:,:,pattern_idx]
                non_interacting_faces_object = surface_mesh(
                    non_interacting_facets,
                    color=[255/255,0/255,0/255,0.5],
                )
                script.append(non_interacting_faces_object)
                interacting_idx = np.full_like(current_grid_idx,fill_value=1)
                interacting_idx[np.where(non_interacting_idx>0)[0]] = 0 #subtract ones that are not interacting with the snake
                interacting_facets = facets_2[:,:,current_grid_idx[np.where(interacting_idx>0)[0]]]
                interacting_faces_object = surface_mesh(
                    interacting_facets,
                    color=[0/255,255/255,0/255,0.5],
                )
                script.append(interacting_faces_object)
            
            sand_plane = plane(
                normal="z",
                shift = -0.89,
                image="3D_models/sand.jpeg",
                clipped_by= "sphere{ <0.8147832,0.25685636,-0.99569502>, 2.354682413006097 }",
            )
            script.append(sand_plane)
            pov_script = "\n".join(script)

            # Write .pov script file
            file_path = os.path.join(output_path, "frame_{:04d}".format(frame_number))
            with open(file_path + ".pov", "w+") as f:
                f.write(pov_script)
            batch.append(file_path)

    # Process POVray
    # For each frames, a 'png' image file is generated in OUTPUT_IMAGE_DIR directory.
    pbar = tqdm(total=len(batch), desc="Rendering")  # Progress Bar
    if MULTIPROCESSING:
        func = partial(
            render,
            width=WIDTH,
            height=HEIGHT,
            display=DISPLAY_FRAMES,
            pov_thread=THREAD_PER_AGENT,
        )
        with Pool(NUM_AGENT) as p:
            for message in p.imap_unordered(func, batch):
                # (TODO) POVray error within child process could be an issue
                pbar.update()
    else:
        for filename in batch:
            render(
                filename,
                width=WIDTH,
                height=HEIGHT,
                display=DISPLAY_FRAMES,
                pov_thread=multiprocessing.cpu_count(),
            )
            pbar.update()

    # Create Video using moviepy
    for view_name in stage_scripts.keys():
        imageset_path = os.path.join(OUTPUT_IMAGES_DIR, view_name)
        imageset = [
            os.path.join(imageset_path, path)
            for path in os.listdir(imageset_path)
            if path[-3:] == "png"
        ]
        imageset.sort()
        filename = OUTPUT_FILENAME + "_" + view_name + ".mp4"
        clip = ImageSequenceClip(imageset, fps=FPS)
        clip.write_videofile(filename, fps=FPS)
