__doc__ = """This file is for setting an environment for snake reaching a target. 
The snake is activated by a fixed lateral undulation and controled by lifting wave
characterized by two paramters: lift_ratio and phase.
Environment set in this file is interfaced with stable-baselines and OpenAI Gym. 
It is shown that this environment works with PPO, TD3, DDPG, TRPO and SAC."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import sys
from shapely.geometry import Polygon, Point
import pickle
import os

from elastica import *
from elastica._calculus import _isnan_check
from elastica.timestepper.__init__ import extend_stepper_interface
from SnakeRL_postprocessing import (
    plot_snake_velocity,
    plot_video_with_target,
    plot_curvature,
    plot_control_parameters,
    plot_snake_COM,
)

from snake_ForceAction import (
    MuscleTorquesWithRL_2Actions,
    FPFActions,
)
from dissipation_relaxation import *
from SnakeIntegrator import BoundaryError

# oscillators
from FPF import *

# Set base simulator class
class SnakeSimulator(BaseSystemCollection, Constraints, Forcing, Damping, CallBacks):
    pass


class Environment(gym.Env):
    """

    Custom environment that follows OpenAI Gym interface. This environment generates a
    snake (Cosserat rod) that tries to reach a target. Target is currently a fixed point on the ground defined
    by the user. Controller has to select control parameters (stored in action) and input to step class method.
    Control parameters are lift_ratio and phase (between [-1,1]) that used to generate lifting body wave that
    alters snake's tarjectory and orientation.

    Attributes
    ----------
    n_elem : int
        Cosserat rod number of elements.
    final_time : float
        Final simulation time.
    time_step : float
        Simulation time-step.
    target_position :  numpy.ndarray
        1D (3,) array containing data with 'float' type.
        Initial target position, If mode is 2 or 4 target randomly placed.
    num_steps_per_update : int
        Number of Elastica simulation steps, before updating the actions by control algorithm.
    action : numpy.ndarray
        1D array containing data with 'float' type.
        Action consists of 4 variables [period, lateral_ratio, lift_ratio, phase]
    action_space : spaces.Box
        1D array containing data with 'float' type in range [-1., 1.].
    obs_state_points : int
        Number of feedback variables used for state information.
    observation_space : spaces.Box
        1D ( total_number_of_states,) array containing data with 'float' type.
        State information of the systems are stored in this variable.
    mode : int
        There are 4 modes available.
        mode=1 fixed target position to be reached (default)
        mode=2 randomly placed fixed target position to be reached. Target position changes every reset call.
        mode=3 moving target on fixed trajectory.
        mode=4 randomly moving target.
    COLLECT_DATA_FOR_POSTPROCESSING : boolean
        If true data from simulation is collected for post-processing. If false post-processing making videos
        and storing data is not done.
    E : float
        Young's modulus of the snake (Cosserat rod).
    damping_constant : float
        Dissipation constant of the snake (Cosserat rod) using the AnalyticalLinearDamper(_Relaxation).
    COLLECT_CONTROL_POINTS_DATA : boolean
        If true actions are stored throughout the simulation.
    total_learning_steps : int
        Total number of steps, controller is called. Also represents how many times actions changed throughout the
        simulation.
    shearable_rod : object
        shearable_rod or arm is Cosserat Rod object.
    activation_period_ratio_phase :  list    
        Contains the control parameters
    list_of_paramters : defaultdict(list)
        Records control parameters throughout the simulation.
    post_processing_dict_rod : defaultdict(list)
        Contains the data collected by rod callback class. It stores the time-history data of rod and only initialized
        if COLLECT_DATA_FOR_POSTPROCESSING=True.
    step_skip : int
        Determines the data collection step for callback functions. Callback functions collect data every step_skip.
    """

    # Required for OpenAI Gym interface
    metadata = {"render.modes": ["human"]}

    """
    FOUR modes: (specified by mode)
    1. fixed target position to be reached (default: need target_position parameter)
    2. random fixed target position to be reached
    3. fixed trajectory to be followed
    4. random trajectory to be followed (no need to worry in current phase)
    """

    def __init__(
        self,
        final_time,
        num_steps_per_update,
        target_position,
        FPF_OPTION,
        FPF_COLLECT_DATA,
        USE_OBJ_PLANE,
        rand_gen,
        COLLECT_DATA_FOR_POSTPROCESSING=False,
        MESH_COLLECT_DATA = False,
        sim_dt=1e-4,
        n_elem=25,
        case=0,
        plane_normal = np.array([0.0,0.0,1.0]),
        fixed_target = False,
        lift_bounds = (0.0,1.0),
        phase_bounds = (0.0,1.0),
        isotropic = False,
        snake_start = np.array([0.0,0.0,0.0]),
        *args,
        **kwargs,
    ):
        """

        Parameters
        ----------
        final_time : float
            Final simulation time.
        n_elem : int
            Snake (Cosserat rod) number of elements.
        num_steps_per_update : int
            Number of Elastica simulation steps, before updating the actions by control algorithm.
        number_of_control_points : int
            Number of control points for beta-spline that generate muscle torques.
        target_position :  numpy.ndarray
            1D (3,) array containing data with 'float' type.
            Initial target position, If mode is 2 or 4 target randomly placed.
        FPF_OPTION :  boolean
            If true, feedback particle filters will be added to the simulation, and
            states will be represented using oscillator phases.
        FPF_COLLECT_DATA : boolean
            Whether or not collecting FPF data. As default, set false during learning, and true 
            when running a specific case with learnt policy.
        USE_OBJ_PLANE : boolean
            Whether or not using terrains defined through an external obj file.
            If false, using planes or boundaries defined in AnisotropicKineticCoulomb_3DTerrain_Interaction
        COLLECT_DATA_FOR_POSTPROCESSING : boolean
            If true data from simulation is collected for post-processing. If false post-processing making videos
            and storing data is not done.
        sim_dt : float
            Simulation time-step
        case : int
            There are 4 modes available.
            mode=1 fixed target position to be reached (default)
            mode=2 randomly placed fixed target position to be reached. Target position changes every reset call.
            mode=3 moving target on fixed trajectory.
            mode=4 randomly moving target.
        COLLECT_CONTROL_POINTS_DATA : boolean
            If true actions or selected control points by the controller are stored throughout the simulation.
        *args
            Variables length arguments. Currently, *args are not used.
        **kwargs
            Arbitrary keyword arguments.
            * E : float
                Young's modulus of the snake (Cosserat rod). 
            * damping_constant : float
                Dissipation constant of the snake (Cosserat rod). 
            * target_v : float
                Target velocity for moving taget, if mode=3,4 it is used.
            * boundary : numpy.ndarray
                1D (6,) array containing data with 'float' type.
                boundary used if mode=2,4. It determines the rectangular space, that target can move and  minimum
                and maximum of this space are given for x, y, and z coordinates. (xmin, xmax, ymin, ymax, zmin, zmax)

        """
        super(Environment, self).__init__()
        # Integrator type
        self.StatefulStepper = PositionVerlet()

        self.isotropic = isotropic
        self.lift_bounds = lift_bounds
        self.phase_bounds = phase_bounds

        # Simulation parameters
        self.final_time = final_time
        self.h_time_step = sim_dt  # this is a stable time step
        self.total_steps = int(self.final_time / self.h_time_step)
        self.time_step = np.float64(float(self.final_time) / self.total_steps)
        self.period = 1.0         
        print("Total steps", self.total_steps)
        # Video speed
        self.rendering_fps = 10
        self.step_skip = int(1.0 / (self.rendering_fps * self.time_step))

        # target position
        self.target_position = target_position
        # record target positon history
        self.post_processing_target_dict = defaultdict(list)
        self.snake_length = 0.8
        self.snake_start = snake_start
        self.base_radius = 0.009
        # learning step define through num_steps_per_update
        self.num_steps_per_update = int(num_steps_per_update)
        self.total_learning_steps = int(self.total_steps / self.num_steps_per_update)
        print("Total learning steps", self.total_learning_steps)

        self.plane_normal = plane_normal
        

        self.num_action = int(2)  
        #Action consists of 2 parameter - 
        #lift ratio and phase between lateral and lift
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.num_action,),
            dtype=np.float64,
        )
        self.action = np.zeros(self.num_action)

        #Observation setup -- 1 + 1 + 2 + 3
        #distance between center of mass to target
        #angle between snake orientation and center to target direction
        #center of mass 2D velocity
        #lateral curvature 3 segments (represented through oscillators phases))
        self.case = case

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(7,),
            dtype=np.float64,
        )
        # store previous snake center position for computing average snake velocity for state
        self.snake_center_position_register = np.zeros(3)
        self.dist_register = 0.0
        self.reward_flag_1 = False
        self.reward_flag_2 = False
        self.reward_flag_3 = False     # optional additional reward step, for fresh learning of court size = 5
      
        #FPF flag
        self.FPF_OPTION = FPF_OPTION
        self.FPF_COLLECT_DATA = FPF_COLLECT_DATA
        
        #Terrain options 
        self.USE_OBJ_PLANE = USE_OBJ_PLANE
        self.MESH_COLLECT_DATA = MESH_COLLECT_DATA

        # here we specify 4 tasks that can possibly used
        self.fixed_target = fixed_target
        self.target_step = 0
        self.target_positions = np.empty((3,self.total_steps))
        
        # snake learning on homogeneous/heterogeneous frictional surface
        if (self.case == 1) or (self.case == 3):
            assert "boundary" in kwargs, "need to specify boundary in case 1"
            self.boundary = kwargs["boundary"]
            poly = Polygon(self.boundary)
            min_x, min_y, max_x, max_y = poly.bounds
            for i in range(self.total_steps):
                while True:
                    random_point = Point([rand_gen.uniform(min_x, max_x), rand_gen.uniform(min_y, max_y)])
                    if (random_point.within(poly)):
                        target_point = random_point
                        break
                self.target_positions[:,i] = np.array([target_point.x, target_point.y, 0.0])
        
        # snake learning on slope - NOT INCLUDED IN THE PAPER
        if self.case == 2:
            assert "boundary" in kwargs, "need to specify boundary in case 2"
            self.boundary = kwargs["boundary"]
            poly = Polygon(self.boundary)
            min_x, min_y, max_x, max_y = poly.bounds
            for i in range(self.total_steps):
                while True:
                    random_point = Point([rand_gen.uniform(min_x, max_x), rand_gen.uniform(min_y, max_y)])
                    if (random_point.within(poly)):
                        target_point = random_point
                        break
                self.theta_left = 5*np.pi/180
                self.theta_right = 15*np.pi/180
                self.theta_front = 10*np.pi/180
                self.theta_back = 10*np.pi/180
                plane_left_z = -(target_point.x+self.snake_length)*np.tan(self.theta_left)
                plane_right_z = (target_point.x-self.snake_length)*np.tan(self.theta_right)
                plane_back_z = -(target_point.y+self.snake_length)*np.tan(self.theta_back)
                plane_front_z = (target_point.y-self.snake_length)*np.tan(self.theta_front)
                z_value = max(0,plane_left_z,plane_right_z,plane_back_z,plane_front_z)
                self.target_positions[:,i] = np.array([target_point.x, target_point.y, z_value])
        
        # snake learning on 3D mesh surface
        if self.case == 4:
            from surface_functions import (
                import_surface_from_obj,
                surface_grid,
                calculate_facet_normals_centers_areas,
            )
            povray_viz  = False              # output (re-write) povray surface file for rendering
        
            # SELECT OBJ FILE:
            # THIS IS GRAVEL-MUD GROUND, USED IN FIGURE 5
            model_path = "3D_models/gravel-mud-and-some-dirt/source/model"
            max_extent = 3.5          #3.0
            mesh_rotation = 0.0 
            surface_reorient = [[1, 2],[2, 1]]
            self.facets,facet_vertex_normals = import_surface_from_obj(
                model_path = model_path,
                max_extent = max_extent,
                max_z = 0.44,          #0.4
                rotate = mesh_rotation,
                surface_reorient = surface_reorient,
                povray_viz = povray_viz,
            )
            
            """
            # THIS IS ASPHALT-DEBRIS GROUND, USED IN FIGURE 4
            model_path = "3D_models/cracked-asphalt-with-gravel-low-poly-free/source/debris asfalto 1"
            max_extent = 7.0          #3.0
            surface_reorient = [[1, 2],[2, 1]]
            self.facets,facet_vertex_normals = import_surface_from_obj(
                model_path = model_path,
                max_extent = max_extent,
                max_z = 0.0,          #0.4
                rotate = 0,
                surface_reorient = surface_reorient,
                povray_viz = povray_viz,
            )
            """
                    
            # set to True if you have a grid already made using surface_import_and_grid.py
            import_grid = True
            # create grid
            self.grid_size = np.sqrt((2*self.base_radius)**2+(self.snake_length/n_elem)**2)      #max(2*base_radius,base_length/n_elem)
            if not import_grid:
                self.facets_grid = surface_grid(self.facets,self.grid_size)
            else:
                filename = model_path+"/grid_1_"+str(max_extent)+".dat"
                with open(filename, "rb") as fptr:
                    self.facets_grid = pickle.load(fptr)

                assert self.facets_grid["grid_size"] == self.grid_size, "imported grid has different grid size than for the current snake"
                #assert facets_grid["model_path"] == model_path, "imported grid is for a different model"
                assert self.facets_grid["max_extent"] == max_extent, "imported grid is for a different extent"
                assert self.facets_grid["surface_reorient"] == surface_reorient, "imported grid is for a different surface orientation"
                assert self.facets_grid["rotation"] == mesh_rotation, "imported grid is for a different surface rotation"

            up_direction = None 
            if up_direction is not None:
                self.facets_normals,self.facets_centers,self.facet_areas = calculate_facet_normals_centers_areas(facets = self.facets,up_direction = up_direction)
            else:
                self.facets_normals,self.facets_centers,self.facet_areas = calculate_facet_normals_centers_areas(facets = self.facets,facet_vertex_normals = facet_vertex_normals)
            
            self.n_facets = self.facets.shape[-1]
            self.side_vectors = np.zeros((3,3,self.n_facets)) #coords,sides,faces
            self.side_vectors[:,0,:] = self.facets[:,1,:] - self.facets[:,0,:] #AB
            self.side_vectors[:,1,:] = self.facets[:,2,:] - self.facets[:,0,:] #AC
            self.side_vectors[:,2,:] = self.facets[:,2,:] - self.facets[:,1,:] #BC
            
            # This is the mesh pattern - OPTIONAL, only for creating different frictional heterogeneity on mesh surface
            self.facet_pattern_idx = (self.facets_centers[2,:]<-1.0)
            
            # OPTIONAL SECOND MESH
            self.use_second_mesh = True
            
            if self.use_second_mesh:
                # THIS IS SAND-WAVE, USED IN FIGURE 5
                model_path_2= "3D_models/sand_wave"
                max_extent_2 = 3.5 
                mesh_rotation_2 = -45.0/180.0*np.pi        
                surface_reorient_2 = [[1, 2],[2, 1]]
                self.facets_2,facet_vertex_normals_2 = import_surface_from_obj(
                    model_path = model_path_2,
                    max_extent = max_extent_2,
                    max_z = -0.1, 
                    rotate = mesh_rotation_2,         
                    surface_reorient = surface_reorient_2,
                    povray_viz = povray_viz,
                )
        
                # import grid
                filename_2 = model_path_2+"/grid_1_"+str(max_extent_2)+".dat"
                with open(filename_2, "rb") as fptr:
                    self.facets_grid_2 = pickle.load(fptr)

                assert self.facets_grid_2["grid_size"] == self.grid_size, "imported grid has different grid size than for the current snake"
                assert self.facets_grid_2["max_extent"] == max_extent_2, "imported grid is for a different extent"
                assert self.facets_grid_2["surface_reorient"] == surface_reorient_2, "imported grid is for a different surface orientation"
                assert self.facets_grid_2["rotation"] == mesh_rotation_2, "imported grid is for a different surface rotation"

                up_direction_2 = None 
                if up_direction_2 is not None:
                    self.facets_normals_2,self.facets_centers_2,self.facet_areas_2 = calculate_facet_normals_centers_areas(facets = self.facets_2,up_direction = up_direction_2)
                else:
                    self.facets_normals_2,self.facets_centers_2,self.facet_areas_2 = calculate_facet_normals_centers_areas(facets = self.facets_2,facet_vertex_normals = facet_vertex_normals_2)
            
                self.n_facets_2 = self.facets_2.shape[-1]
                self.side_vectors_2 = np.zeros((3,3,self.n_facets_2)) #coords,sides,faces
                self.side_vectors_2[:,0,:] = self.facets_2[:,1,:] - self.facets_2[:,0,:] #AB
                self.side_vectors_2[:,1,:] = self.facets_2[:,2,:] - self.facets_2[:,0,:] #AC
                self.side_vectors_2[:,2,:] = self.facets_2[:,2,:] - self.facets_2[:,1,:] #BC
            
                # This is the mesh pattern
                self.facet_pattern_idx_2 = (self.facets_centers_2[2,:]<-0.5)
        
        # Collect data is a boolean. If it is true callback function collects
        # rod parameters defined by user in a list.
        self.COLLECT_DATA_FOR_POSTPROCESSING = COLLECT_DATA_FOR_POSTPROCESSING

        self.time_tracker = np.float64(0.0)

        self.max_rate_of_change_of_activation = kwargs.get(
            "max_rate_of_change_of_activation", np.infty
        )

        self.E = kwargs.get("E", 1e6)

        self.damping_constant = kwargs.get("damping_constant", 1e-1)

        self.n_elem = n_elem

    def reset(self,seed=0):
        """

        This class method, resets and creates the simulation environment. First,
        Elastica rod (snake) is initialized and boundary conditions acting on the rod defined.
        Second, target and if there are obstacles are initialized and append to the
        simulation. Finally, call back functions are set for Elastica rods and rigid bodies.

        Returns
        -------

        """
        super().reset(seed=seed)
        self.simulator = SnakeSimulator()

        # setting up test params
        n_elem = self.n_elem
        base_length = self.snake_length
        base_radius = self.base_radius
        if not self.case == 4:
            start = np.array([0.0, 0.0, base_radius])
        else:
            start = np.array([0.8, -3.0, 0.1+base_radius])      # 0.8, -3.0, 0.1+base_radius  for switch mesh     # -0.8, -3.0, -0.05+base_radius for single mesh
        direction = np.array([0.0, 1.0, 0.0])
        normal = np.array([0.0, 0.0, 1.0])
        density = 1000
        damping_constant = self.damping_constant  # dissipation coefficient
        E = self.E  # Young's Modulus
        poisson_ratio = 0.5
        shear_modulus = E / (poisson_ratio + 1.0)

        # reset learning related parameters
        self.snake_center_position_register = np.zeros(3)
        self.dist_register = 0.0
        self.reward_flag_1 = False
        self.reward_flag_2 = False
        self.reward_flag_3 = False

        # create shearable rod
        self.shearable_rod = CosseratRod.straight_rod(
            n_elem,
            start,
            direction,
            normal,
            base_length,
            base_radius,
            density,
            youngs_modulus = E,
            shear_modulus=shear_modulus,
        )
        # Now rod is ready for simulation, append rod to simulation
        self.simulator.append(self.shearable_rod)
        
        # fixed target position to reach
        if self.fixed_target:
            target_position = self.target_position
        
        # random target position to reach within straight boundaries
        # defined through four corner points
        else:
            self.target_position = self.target_positions[:,self.target_step]
            print("Target position:", self.target_position)
            target_position = self.target_position        
            self.target_step += 1
        # To render the target for visualization
        target_radius = 0.04
        self.post_processing_target_dict["position"].append(target_position)
        self.post_processing_target_dict["radius"].append(target_radius)
        
        # Add damping
        USE_RELAXTION_NU = True
        if not USE_RELAXTION_NU:
            # use linear damping with constant damping ratio
            self.simulator.dampen(self.shearable_rod).using(
                AnalyticalLinearDamper,
                damping_constant=damping_constant,
                time_step=self.time_step,
            )
        else:
            # use linear damping with exponentially decaying damping ratio
            initial_damping = 5.0 * damping_constant
            relaxation_time = 0.2                       #0.2 for flat ground       
            self.simulator.dampen(self.shearable_rod).using(
                AnalyticalLinearDamper_Relaxation,
                damping_constant=damping_constant,
                initial_damping = initial_damping,
                relaxation_time = relaxation_time,
                time_step=self.time_step,
            )   
        
        # Add gravitational forces
        gravitational_acc = -9.80665
        self.simulator.add_forcing_to(self.shearable_rod).using(
            GravityForces, acc_gravity=gravitational_acc*self.plane_normal
        )
        
        # Add muscle torques -- lateral wave
        lateral_wave_length = 0.5
        lateral_amp = 25.0*np.array([3e-3, 7e-3, 4e-3, 4e-3, 4e-3, 3e-3])
        # Stack all action variables as RL learning parameter
        self.activation_period_ratio_phase = []
        self.list_of_paramters = defaultdict(list)
        
        # Add lateral muscle torque
        self.simulator.add_forcing_to(self.shearable_rod).using(
            MuscleTorquesWithRL_2Actions,
            base_length=base_length,
            b_coeff=lateral_amp,
            period=self.period,                   # actual period is determined through learning
            wave_number=2.0 * np.pi / lateral_wave_length,
            rest_lengths=self.shearable_rod.rest_lengths,
            direction=normal,
            step_skip=self.step_skip,
            learning_parameters=self.activation_period_ratio_phase,
            ramp_up_time=1.0,
            with_spline=True,
            switch_on_time=0.0,
            max_rate_of_change_of_activation=self.max_rate_of_change_of_activation, 
            is_lateral_wave=True, 
            parameters_profile_recorder=self.list_of_paramters, 
            lift_bounds = self.lift_bounds,
            phase_bounds = self.phase_bounds,
        )
        
        # Add muscle torques -- lifting wave
        # Define lifting wave parameters
        lift_wave_length = lateral_wave_length
        lift_amp = 25.0*np.array(
            [1e-3, 2e-3, 2e-3, 2e-3, 2e-3, 1e-3]
        )

        # applying lifting wave
        self.simulator.add_forcing_to(self.shearable_rod).using(
            MuscleTorquesWithRL_2Actions,
            base_length=base_length,
            b_coeff=lift_amp,
            period=self.period,                   # actual period is determined through learning
            wave_number=2.0 * np.pi / lift_wave_length,
            rest_lengths=self.shearable_rod.rest_lengths,
            direction=normal,       # direction stands for binormal direction for lift wave
            step_skip=self.step_skip,
            learning_parameters=self.activation_period_ratio_phase,
            ramp_up_time=0.01,
            with_spline=True,
            switch_on_time=0.0,
            max_rate_of_change_of_activation=self.max_rate_of_change_of_activation, 
            is_lateral_wave=False,
        )
        
        # Add frictional plane - Select between two options
        # 1. Traditional friction plane and 3D objects created in Elastica environment:
            # list of available ground and obstacles:
            # None - default, plain ground 
            # "bumpy" - regular bumpy ground (matrix of spheres)
            # "rock" - single sphere representing big rocks
            # "pebble" - matrix of spheres representing region made of pebbles
            # "post" - matrix of rigid posts representing grassy ground region 
        # 2. Complex, realistic 3D terrains defined through external .obj files.
    
        # Some common parameters first - define friction ratio etc.
        slip_velocity_tol = 1e-8
        froude = 0.1
        # use average period=1 to compute mu
        mu = base_length / (self.period * self.period * np.abs(gravitational_acc) * froude)
        if not self.isotropic:
            kinetic_mu_array =np.array(
                [mu, 1.5 * mu, 10.0 * mu]
            )  # [forward, backward, sideways]
        else:
            kinetic_mu_array =np.array(
                [mu, mu, mu]
            )  # [forward, backward, sideways]
        static_mu_array = np.zeros(kinetic_mu_array.shape)
        normal_plane = normal
        
         # snake learning on flat surface - FIGURE 2
        if self.case == 1:
            # define plane
            origin_plane = np.array([0.0, 0.0, 0.0])
            list_of_grounds = []         #add plane or obstacles here - default means no obstacles
            write_object = True          #wether or not to write output files of objects for rendering
        
            from HomogeneousKineticCoulombInteraction import (
                AnisotropicKineticCoulomb_3DTerrain_Interaction,
            )
        
            # add plane
            self.simulator.add_forcing_to(self.shearable_rod).using(
                AnisotropicKineticCoulomb_3DTerrain_Interaction,
                k=1e3,
                nu=1e-1,
                plane_origin=origin_plane,
                plane_normal=normal_plane,
                slip_velocity_tol=slip_velocity_tol,
                kinetic_mu_array=kinetic_mu_array,
                list_of_grounds=list_of_grounds,
                write_object=write_object,
                randomize=False,
                block_size = 0.1,
            )
            
        # snake learning on slope - NOT INCLUDED IN THE PAPER
        elif self.case == 2:
            # define plane
            list_of_grounds = []          #add plane or obstacles here
            write_object = True          #wether or not to write output files of objects for rendering
        
            from HomogeneousKineticCoulombInteraction import (
                AnisotropicKineticCoulomb_3DTerrain_Interaction,
            )
        
            # add center plane 
            self.simulator.add_forcing_to(self.shearable_rod).using(
                AnisotropicKineticCoulomb_3DTerrain_Interaction,
                k=1e3,
                nu=1e-1,
                plane_origin=np.array([0.0, 0.0, 0.0]),
                plane_normal=np.array([0.0, 0.0, 1.0]),
                slip_velocity_tol=slip_velocity_tol,
                kinetic_mu_array=kinetic_mu_array,
                list_of_grounds=list_of_grounds,
                write_object=write_object,
                randomize=False,
                block_size = 0.1,
            )
            
            # add front plane
            self.simulator.add_forcing_to(self.shearable_rod).using(
                AnisotropicKineticCoulomb_3DTerrain_Interaction,
                k=1e3,
                nu=1e-1,
                plane_origin=np.array([0.0, self.snake_length, 0.0]),
                plane_normal=np.array([0.0, -np.sin(self.theta_front), np.cos(self.theta_front)]),
                slip_velocity_tol=slip_velocity_tol,
                kinetic_mu_array=kinetic_mu_array,
                list_of_grounds=list_of_grounds,
                write_object=write_object,
                randomize=False,
                block_size = 0.1,
            )
            # add back plane
            self.simulator.add_forcing_to(self.shearable_rod).using(
                AnisotropicKineticCoulomb_3DTerrain_Interaction,
                k=1e3,
                nu=1e-1,
                plane_origin=np.array([0.0, -self.snake_length, 0.0]),
                plane_normal=np.array([0.0, np.sin(self.theta_back), np.cos(self.theta_back)]),
                slip_velocity_tol=slip_velocity_tol,
                kinetic_mu_array=kinetic_mu_array,
                list_of_grounds=list_of_grounds,
                write_object=write_object,
                randomize=False,
                block_size = 0.1,
            )
            # add right plane
            self.simulator.add_forcing_to(self.shearable_rod).using(
                AnisotropicKineticCoulomb_3DTerrain_Interaction,
                k=1e3,
                nu=1e-1,
                plane_origin=np.array([self.snake_length, 0.0, 0.0]),
                plane_normal=np.array([-np.sin(self.theta_right), 0.0, np.cos(self.theta_right)]),
                slip_velocity_tol=slip_velocity_tol,
                kinetic_mu_array=kinetic_mu_array,
                list_of_grounds=list_of_grounds,
                write_object=write_object,
                randomize=False,
                block_size = 0.1,
            )
            # add left plane
            self.simulator.add_forcing_to(self.shearable_rod).using(
                AnisotropicKineticCoulomb_3DTerrain_Interaction,
                k=1e3,
                nu=1e-1,
                plane_origin=np.array([-self.snake_length, 0.0, 0.0]),
                plane_normal=np.array([np.sin(self.theta_left), 0.0, np.cos(self.theta_left)]),
                slip_velocity_tol=slip_velocity_tol,
                kinetic_mu_array=kinetic_mu_array,
                list_of_grounds=list_of_grounds,
                write_object=write_object,
                randomize=False,
                block_size = 0.1,
            )
        
        # snake learning on heterogeneous flat surface - FIGURE 3
        elif self.case == 3:
            from HeterogeneousKineticCoulombInteraction import (
                HeterogeneousKineticCoulomb_3DTerrain_Interaction,
            )
            from HeterogeneousKineticCoulombInteractionStrip import (
                HeterogeneousKineticCoulomb_3DTerrain_Interaction_Strip,
            )
            # add a heterogeneous plane with changing friction ratio
            # SELECT GROUND TYPE
            # Circular patterns - FIGURE 3, GORUND TYPE 1 and 2
            self.simulator.add_forcing_to(self.shearable_rod).using(
                    HeterogeneousKineticCoulomb_3DTerrain_Interaction,
                    k=1e3,
                    nu=1e-1,
                    plane_origin=np.array([0.0, 0.0, 0.0]),
                    plane_normal=np.array([0.0, 0.0, 1.0]),
                    slip_velocity_tol=slip_velocity_tol,
                    kinetic_mu_array=np.array([mu, 1.5 * mu, 1.0 * mu]),
                    kinetic_mu_sideways_pattern=10.0 * mu,
                    pattern_center=np.array([0.0, 0.0, 0.0]),
                    pattern_radius=3.0*self.snake_length, 
                )
           
            """
            # STRIP - FIGURE 3, GORUND TYPE 3 and 4
            self.simulator.add_forcing_to(self.shearable_rod).using(
                    HeterogeneousKineticCoulomb_3DTerrain_Interaction_Strip,
                    k=1e3,
                    nu=1e-1,
                    plane_origin=np.array([0.0, 0.0, 0.0]),
                    plane_normal=np.array([0.0, 0.0, 1.0]),
                    slip_velocity_tol=slip_velocity_tol,
                    kinetic_mu_array=np.array([mu, 1.5 * mu, 1.0 * mu]),
                    kinetic_mu_sideways_pattern=10.0 * mu,
                    pattern_center=np.array([[0.0, 0.0, 0.0]]),
                    pattern_radius=np.array([3.0*self.snake_length]),         # half of the pattern width in strip case
                    pattern_axis=np.array([0]),                               # for strip case only
                )
            """

        # snake learning on mesh-based surface - FIGURE 4 AND 5 
        elif self.case == 4:
            # fetch a couple of functions to load and render obj
            from CustomFrictionSurface import (
                CustomFrictionalSurfaceGrid,
            )
            self.mesh_contact_callback = defaultdict(list)

            self.simulator.add_forcing_to(self.shearable_rod).using(
                CustomFrictionalSurfaceGrid,
                k=1.5,                         # SELECT VALUE: USE 1.5 for gravel-mud (FIGURE 5)    USE 5e0 for asphalt debris  (FIGURE 4)
                nu=5e-2,                       # SELECT VALUE: USE 5e-2 for gravel-mud (FIGURE 5)   USE 5e-3 for asphalt debris (FIGURE 4)  
                facets=self.facets,
                facets_centers = self.facets_centers,
                facets_normals = self.facets_normals,
                side_vectors = self.side_vectors,
                facets_grid=self.facets_grid,
                grid_size=self.grid_size,
                slip_velocity_tol=slip_velocity_tol,
                static_mu_array=np.array([0.0, 0.0, 0.0]),
                kinetic_mu_array=np.array([mu, 1.5 * mu, 10.0 * mu]),
                kinetic_mu_sideways_pattern= 10.0 * mu,
                facet_pattern_idx = self.facet_pattern_idx,
                gamma = 0.1,
                step_skip = self.step_skip,
                callback_params = self.mesh_contact_callback,
                callback = self.MESH_COLLECT_DATA,
            )
            
            if self.use_second_mesh:
                self.mesh_contact_callback_2 = defaultdict(list)
                self.simulator.add_forcing_to(self.shearable_rod).using(
                    CustomFrictionalSurfaceGrid,
                    k=1e1,                        # SELECT VALUE: USE 1e1 for sand wave  (FIGURE 5)
                    nu=1e-2,                      # SELECT VALUE: USE 1e-2 for sand wave (FIGURE 5)
                    facets=self.facets_2,
                    facets_centers = self.facets_centers_2,
                    facets_normals = self.facets_normals_2,
                    side_vectors = self.side_vectors_2,
                    facets_grid=self.facets_grid_2,
                    grid_size=self.grid_size,
                    slip_velocity_tol=slip_velocity_tol,
                    static_mu_array=np.array([0.0, 0.0, 0.0]),
                    kinetic_mu_array=np.array([mu, 1.5 * mu, 1.0 * mu]),
                    kinetic_mu_sideways_pattern= 1.0 * mu,
                    facet_pattern_idx = self.facet_pattern_idx_2,
                    gamma = 0.1,
                    step_skip = self.step_skip,
                    callback_params = self.mesh_contact_callback_2,
                    callback = self.MESH_COLLECT_DATA,
                ) 
        
        #set up coupled oscillator groups
        if self.FPF_OPTION:
            self.n_sensor = 2                  #number of oscillator groups
            self.n_particle = 100              #number of oscillators in each group
            omega_0 = 2.0*np.pi / self.period  #angular velocity 
            sigma_W = 0.03                #internal sensory noise level
            delta = 0.01                 #initial distribution
            learning_rate = 3.0          #update rate for h function (learning radius)
            step_skip_oscillators = int(25)   #number of steps per update
            time_step_oscillators = self.time_step * step_skip_oscillators
            if self.FPF_COLLECT_DATA:
                self.oscillators_recorder = defaultdict(list)
            else:
                self.oscillators_recorder = None
            
            #always learning the radius of h function
            sin = np.array([[0.0, 0.0] for ns in range(self.n_sensor)])
            cos = np.array([[0.0] for ns in range(self.n_sensor)])
            #initializing h function and filter
            h_fun = H_fun(cos, sin)
            self.filter = Filter(n_particle=self.n_particle, omega_0=omega_0, sigma_W=sigma_W, 
                                delta=delta, h_fun=h_fun, learning=True, 
                                learning_rate=learning_rate, recorder=self.oscillators_recorder)
            
            #FPF actions - curvature sensing and feedback activations
            start_end = [[20, 30], [20, 30]]
            self.simulator.add_forcing_to(self.shearable_rod).using(
                FPFActions,
                n_sensor=self.n_sensor, 
                FPF = self.filter,
                start_end = start_end, 
                dt = time_step_oscillators,
                base_length = base_length,
                normal_direction = normal,
                step_skip = step_skip_oscillators,
            )        

        # Add call backs
        class ContinuumSnakeCallBack(CallBackBaseClass):
            """
            Call back function for continuum snake
            """

            def __init__(self, step_skip: int, callback_params: dict):
                CallBackBaseClass.__init__(self)
                self.every = step_skip
                self.callback_params = callback_params

            def make_callback(self, system, time, current_step: int):
                if current_step % self.every == 0:
                
                    self.callback_params["time"].append(time)
                    self.callback_params["step"].append(current_step)
                    self.callback_params["position"].append(
                        system.position_collection.copy()
                    )
                    self.callback_params["radius"].append(
                        system.radius.copy()
                    )
                    self.callback_params["velocity"].append(
                        system.velocity_collection.copy()
                    )
                    self.callback_params["avg_velocity"].append(
                        system.compute_velocity_center_of_mass()
                    )
                    self.callback_params["center_of_mass"].append(
                        system.compute_position_center_of_mass()
                    )
                    self.callback_params["curvature"].append(system.kappa.copy())
                    
                    return

        if self.COLLECT_DATA_FOR_POSTPROCESSING:
            # Collect data using callback function for postprocessing
            self.post_processing_dict = defaultdict(list)
            # list which collected data will be append
            # set the diagnostics for rod and collect data
            self.simulator.collect_diagnostics(self.shearable_rod).using(
                ContinuumSnakeCallBack,
                step_skip=self.step_skip,
                callback_params=self.post_processing_dict,
            )

        # Finalize simulation environment. After finalize, you cannot add
        # any forcing, constrain or call back functions
        self.simulator.finalize()

        # do_step, stages_and_updates will be used in step function
        self.do_step, self.stages_and_updates = extend_stepper_interface(
            self.StatefulStepper, self.simulator
        )

        # set state
        state = self.get_state()

        # reset on_goal
        self.on_goal = 0
        # reset current_step
        self.current_step = 0
        # reset time_tracker
        self.time_tracker = np.float64(0.0)
        # reset previous_action
        self.previous_action = None

        # After resetting the environment return state information
        return state,1

    def sampleAction(self):
        """
        Sample usable random actions are returned.

        Returns
        -------
        numpy.ndarray
            1D array containing data with 'float' type, in range [0, 1].
        """
        random_action = np.random.rand(self.num_action)
        return random_action

    def get_state(self):
        """
        Returns current state of the system to the controller.

        Returns
        -------
        numpy.ndarray
            1D (number_of_states) array containing data with 'float' type.
            Size of the states depends on the problem.
            
            distance between center of mass to target
            angle between snake orientation and center to target direction
            center of mass 2D velocity
            lateral curvature 3 segments 
        """
        def unit_vector(vector):
            return vector / np.linalg.norm(vector)
        
        def angle_between(v1, v2):
            v1_u = unit_vector(v1)
            v2_u = unit_vector(v2)
            return np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0))
        
        snake_center_position = self.shearable_rod.compute_position_center_of_mass()
        snake_head_position = self.shearable_rod.position_collection[..., -1]
        snake_orientation = (self.shearable_rod.position_collection[..., -1] 
                            - self.shearable_rod.position_collection[..., 0])
        center_to_target = self.target_position - snake_center_position
        head_to_target = self.target_position - snake_head_position
        
        # normalize distance by the size of the court
        distance_to_target = np.linalg.norm(head_to_target) / (3.0*self.snake_length)
        
        # normalize angle to target by pi
        angle_to_target_sign = np.sign(np.cross(snake_orientation, head_to_target)[2])
        angle_to_target = angle_to_target_sign * angle_between(
                            snake_orientation, head_to_target) / np.pi
        
        # compute average snake center velocity over one period
        # normalize snake velocity by applying different scaling factor in each direction
        snake_velocity_scaling = np.array([5.0,5.0,10.0]) 
        snake_center_displacement = snake_center_position.flatten() - self.snake_center_position_register.flatten()
        snake_center_velocity = snake_velocity_scaling * snake_center_displacement / self.period
        self.snake_center_position_register = snake_center_position.copy()
       
        #use oscillator filtered estimates
        current_measurement = np.zeros(self.n_sensor)
        
        if self.FPF_OPTION:
            # sensing the lateral force magnitude over each cycle
            # rescale to [-1, 1]
            current_measurement = self.filter.h_bar_integral.flatten() - self.filter.h_bar_register.flatten()
            current_measurement_rescale = 4.0 * current_measurement - 1.0
            self.filter.h_bar_register_update() 
        else:
            for i in range(self.n_sensor):
                current_curvature_sign = np.sign(
                np.cross(
                    self.shearable_rod.tangents[:,self.start_end[i][0]],
                    self.shearable_rod.tangents[:,self.start_end[i][1]])[2]
                )
                current_measurement[i] = (
                current_curvature_sign
                * angle_between(
                    self.shearable_rod.tangents[:,self.start_end[i][0]],
                    self.shearable_rod.tangents[:,self.start_end[i][1]])
                / np.sum(self.shearable_rod.rest_lengths[self.start_end[i][0]:self.start_end[i][1]])
                )


        state = np.concatenate(
        (
                np.array([distance_to_target]),
                np.array([angle_to_target]),
                snake_center_velocity,
                current_measurement_rescale,
        )
        )
        
        #print(state)
        return state

    def step(self, action):
        """
        This method integrates the simulation number of steps given in num_steps_per_update, using the actions
        selected by the controller and returns state information, reward, and done boolean.

        Parameters
        ----------
        action :  numpy.ndarray
            1D (2,) array containing data with 'float' type.
            Lift_ratio and phase selected by RL algorithm.

        Returns
        -------
        state : numpy.ndarray
            1D (number_of_states) array containing data with 'float' type.
            Size of the states depends on the problem.
        reward : float
            Reward after the integration.
        done: boolean
            Stops, simulation or training if done is true. This means, simulation reached final time or NaN is
            detected in the simulation.

        """

        # action contains the lift_ration and phase, in range [0,1]
        self.action = action

        # set action parameters
        self.activation_period_ratio_phase[:] = action[:]
        
        # apply instantaneous lift amp 
        #if self.current_step % 5 ==0:
        #    print(self.activation_period_ratio_phase)
        #    self.activation_period_ratio_phase[0] *= 1.0

        """ Done is a boolean to reset the environment before episode is completed """
        done = False

        # Do multiple time step of simulation for <one learning step>
        for _ in range(self.num_steps_per_update):
            try:
                self.time_tracker = self.do_step(
                    self.StatefulStepper,
                    self.stages_and_updates,
                    self.simulator,
                    self.time_tracker,
                    self.time_step,
                )
                #print(self.time_tracker)
            except BoundaryError:
                print("Snake left surface boundary, ending simulation")
                done = True
                break
        
        self.current_step += 1
        
        # observe current state: current as sensed signal
        state = self.get_state()

        # distance from center to tarrget
        dist = state[0]
        
        """ Reward Engineering """
        # reward_dist = -np.square(dist).sum()
        # reward = 1.0 * reward_dist

        # Position of the rod cannot be NaN, it is not valid, stop the simulation
        invalid_values_condition = _isnan_check(self.shearable_rod.position_collection)

        if invalid_values_condition == True:
            print(" Nan detected, exiting simulation now")
            self.shearable_rod.position_collection = np.zeros(
                self.shearable_rod.position_collection.shape
            )
            reward = -1000
            state = self.get_state()
            done = True
        
        # new reward fucntion - 
        # possitive reward given when getting closer to the target
        # penalty on time
        # penalty on energy expenses when using lift
        
        reward = 10.0*(self.dist_register - dist) 
        # - 0.04/3.0*self.time_tracker*(0.5*self.action[0]+0.5)**2
        self.dist_register = dist
        #- 3e-5*self.time_tracker**3 - 0.02/3.0*self.time_tracker*(0.5*self.action[0]+0.5)**2

        if (np.isclose(dist, 0.0, atol=0.5).all()) and (self.reward_flag_1 == False):
            reward += 1
            self.reward_flag_1 = True
        if (np.isclose(dist, 0.0, atol=0.25).all()) and (self.reward_flag_2 == False):
            reward += 5
            self.reward_flag_2 = True
        #if (np.isclose(dist, 0.0, atol=0.1).all()) and (self.reward_flag_3 == False):
        #    reward += 10
        #    self.reward_flag_3 = True        
        if np.isclose(dist, 0.0, atol=0.1).all():
            reward += 10
            self.on_goal += self.time_step
            done = True
        else:
            self.on_goal = 0

        if (self.current_step >= self.total_learning_steps or done == True):
            done = True
            if reward > 0:
                print(
                    " Reward greater than 0! Reward: %0.3f, Distance: %0.3f "
                    % (reward, dist)
                )
            else:
                print(
                    " Finished simulation. Reward: %0.3f, Distance: %0.3f"
                    % (reward, dist)
                )
        """ Done is a boolean to reset the environment before episode is completed """

        self.previous_action = action

        return state, reward, done,False, {"ctime": self.time_tracker}

    def render(self, mode="human"):
        """
        This method does nothing, it is here for interfacing with OpenAI Gym.

        Parameters
        ----------
        mode

        Returns
        -------

        """
        return

    def post_processing(self, filename_video, SAVE_VIDEO=False, SAVE_DATA=False, **kwargs):
        """
        Make video 3D of arm movement in time, and store the arm, target, obstacles, and actuation
        data.

        Parameters
        ----------
        filename_video : str
            Names of the videos to be made for post-processing.
        SAVE_DATA : boolean
            If true collected data in simulation saved.
        **kwargs
            Arbitrary keyword arguments.
        Returns
        -------

        """

        if self.COLLECT_DATA_FOR_POSTPROCESSING:
        
            filename_plot = "continuum_snake_velocity.png"
            control_parameters_filename = "control_parameters_x_{0}_y_{1}.eps".format(self.target_position[0],self.target_position[1])
            snake_center_mass_filename = "snake_center_x_{0}_y_{1}.eps".format(self.target_position[0],self.target_position[1])
            #plot_snake_velocity(self.post_processing_dict, 2.0, filename_plot)
            #plot_curvature(self.post_processing_dict, self.shearable_rod.rest_lengths, 2.0)
            #plot_control_parameters(self.list_of_paramters,save_fig=True,filename = control_parameters_filename)
            #plot_snake_COM(self.post_processing_dict, self.post_processing_target_dict,save_fig=True, filename = snake_center_mass_filename)

            if SAVE_VIDEO:
                plot_video_with_target(
                    self.post_processing_dict,
                    self.post_processing_target_dict,
                    video_name=filename_video,
                    fps=self.rendering_fps,
                    xlim=(-6, 6),
                    ylim=(-6, 6),
                )
            
            if self.FPF_COLLECT_DATA:
                time_stamps = np.array(self.oscillators_recorder["time"])
                FPF_measurements = np.array(self.oscillators_recorder["lateral_forces"])
                FPF_h_bar = np.array(self.oscillators_recorder["h_bar"])
                FPF_h_bar_integral = np.array(self.oscillators_recorder["h_bar_integral"])
                FPF_theta_phase = np.array(self.oscillators_recorder["theta_phase"])
                FPF_correction = np.array(self.oscillators_recorder["correction"])
                
                for i_sensor in range(self.n_sensor):
                    file_name = "oscillator_"+str(i_sensor)+"_results.txt"
                    file_oscillator_0 = open(file_name,"a")
                    for i in range(len(time_stamps)):
                        file_oscillator_0.writelines("%f %f %f %f %f \n"% (time_stamps[i],FPF_measurements[i,i_sensor],FPF_h_bar[i,i_sensor],FPF_h_bar_integral[i,i_sensor],FPF_theta_phase[i,i_sensor]))
                    file_oscillator_0.close()
                
            
                for i in range(self.n_sensor):
                    fig = plt.figure(figsize=(10, 8), frameon=True, dpi=150)
                    plt.rcParams.update({"font.size": 16})
                    ax = fig.add_subplot(111)
                    ax.grid(which="minor", color="k", linestyle="--")
                    ax.grid(which="major", color="k", linestyle="-")
                    ax2 = ax.twinx() 
        
                    ax.plot(
                        time_stamps, FPF_measurements[:,i], "r-", label="measurements",
                    )
                    ax.plot(
                        time_stamps, FPF_h_bar_integral[:,i], "k-", label="h_bar",
                    )
                    ax2.plot(
                        time_stamps, FPF_theta_phase[:,i], "--", color ='tab:blue', linewidth = 1, label="theta_phase",
                    )
        
                    ax.set_xlabel("time [s]", fontsize=16)
                    fig.legend(prop={"size": 20})
                    #plt.xlim(0, 20) 
                    plt.show()
                    plt.close(plt.gcf())
            
            if SAVE_DATA == True:
                import os

                save_folder = os.path.join(os.getcwd(), "data")
                os.makedirs(save_folder, exist_ok=True)

                # Transform nodal to elemental positions
                position_rod = np.array(self.post_processing_dict["position"])
                position_rod = 0.5 * (position_rod[..., 1:] + position_rod[..., :-1])

                np.savez(
                    os.path.join(save_folder, "snake_data.npz"),
                    position_rod=position_rod,
                    radii_rod=np.array(self.post_processing_dict["radius"]),
                    n_elems_rod=self.shearable_rod.n_elems,
                    position_target=np.array(
                        self.post_processing_target_dict["position"]
                    ),
                    radius_target=np.array(self.post_processing_target_dict["radius"]),
                    center_mass=np.array(self.post_processing_dict["center_of_mass"]),
                )

                np.savez(
                    os.path.join(save_folder, "control_parameter.npz"),
                    lift_ratio=np.array(
                        self.list_of_paramters["lift_ratio"]
                    ),
                    phase=np.array(
                        self.list_of_paramters["phase"]
                    ),
                )

        else:
            raise RuntimeError(
                "call back function is not called anytime during simulation, "
                "change COLLECT_DATA=True"
            )
