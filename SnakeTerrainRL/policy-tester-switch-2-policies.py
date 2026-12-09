__doc__ = """This script is to train or run a policy for the snake reaching target problem."""
import os
import numpy as np
import sys

import argparse
import matplotlib
import matplotlib.pyplot as plt

import gymnasium as gym
import copy

# Import stable baseline
from stable_baselines3.common.monitor import load_results

from stable_baselines3 import PPO
from gymnasium.utils import seeding

from stable_baselines3.common.results_plotter import ts2xy

# Import simulation environment
from set_environment import Environment

def get_valid_filename(s):
    import re

    s = str(s).strip().replace(" ", "_")
    return re.sub(r"(?u)[^-\w.]", "", s)


def moving_average(values, window):
    """
    Smooth values by doing a moving average
    :param values: (numpy array)
    :param window: (int)
    :return: (numpy array)
    """
    weights = np.repeat(1.0, window) / window
    return np.convolve(values, weights, "valid")


def plot_results_smoothed(log_folder, title="Learning Curve"):
    """
    plot the results
    :param log_folder: (str) the save location of the results to plot
    :param title: (str) the title of the task to plot
    """
    x, y = ts2xy(load_results(log_folder), "timesteps")
    y = moving_average(y, window=250)
    # Truncate x
    x = x[len(x) - len(y) :]
    fig = plt.figure(title)
    plt.plot(x, y)
    plt.xlabel("Number of Timesteps")
    plt.ylabel("Rewards")
    plt.title(title + " Smoothed")
    plt.savefig(title + ".png")
    plt.show()
    plt.close(plt.gcf())

class Store_as_array(argparse._StoreAction):
    def __call__(self, parser, namespace, values, option_string=None):
        values = np.array(values)
        return super().__call__(parser, namespace, values, option_string)
        
parser = argparse.ArgumentParser()
parser.add_argument(
    "--case", type=int, required=True
)
parser.add_argument('--policy', type=str,help='policy name',required=True)
parser.add_argument('--isotropic', action='store_true')
parser.add_argument('--an-isotropic', dest='feature', action='store_false')
parser.set_defaults(isotropic=False)
parser.add_argument('--lift_bounds', action=Store_as_array, type=float, nargs='+',
 help='lift_bounds, format --lift_bounds lower_bound upper_bound', required=True)

parser.add_argument('--phase_bounds', action=Store_as_array, type=float, nargs='+',
 help='phase_bounds, format --phase_bounds lower_bound upper_bound', required=True)
parser.add_argument(
    "--x", type=float, required=True
)
parser.add_argument(
    "--y", type=float, required=True
)
parser.add_argument(
    "--snake_x", type=float, 
)
parser.add_argument(
    "--snake_y", type=float, 
)
parser.add_argument(
    "--policy_2", type=str, help='optional second policy name', required=False
)
args = parser.parse_args()

########### environment info ###########

def custom_env(TRAIN):
    case = args.case
    # Set simulation final time
    final_time = 100
    # target position  -- height of the target equals to snake radius 
    x = args.x
    y= args.y
    if case == 2:
        snake_length = 0.8
        theta_left = 5*np.pi/180
        theta_right = 15*np.pi/180
        theta_front = 10*np.pi/180
        theta_back = 10*np.pi/180
        plane_left_z = -(x+snake_length)*np.tan(theta_left)
        plane_right_z = (x-snake_length)*np.tan(theta_right)
        plane_back_z = -(y+snake_length)*np.tan(theta_back)
        plane_front_z = (y-snake_length)*np.tan(theta_front)
        z_value = max(0,plane_left_z,plane_right_z,plane_back_z,plane_front_z)
    else:
        z_value = 0
    target_position = [x,y, z_value]
    # learning step skip
    # 1st 1e2
    # 2nd 20
    _np_random, seed = seeding.np_random(0)
    num_steps_per_update = 2000

    sim_dt = 5.0e-4
    # try this number first, otherwise = 0.01
    max_rate_of_change_of_activation = np.infty
    print("rate of change", max_rate_of_change_of_activation)
    d = 3 #number of snake lengths

    env = Environment(
        final_time=final_time,
        num_steps_per_update=num_steps_per_update,
        COLLECT_DATA_FOR_POSTPROCESSING=not TRAIN,
        target_position=target_position,
        FPF_OPTION=True,
        FPF_COLLECT_DATA=not TRAIN, 
        MESH_COLLECT_DATA=False, 
        USE_OBJ_PLANE=False,
        E=1e6,
        sim_dt=sim_dt,
        n_elem=50,
        damping_constant=1e-1,
        case=case,
        plane_normal = np.array([0.0,0.0,1.0]),
        boundary = [(-d*0.8,d*0.8),(d*0.8,d*0.8),(d*0.8,-d*0.8),(-d*0.8,-d*0.8)],
        max_rate_of_change_of_activation=max_rate_of_change_of_activation,
        rand_gen = _np_random,
        fixed_target = True,
        lift_bounds = args.lift_bounds,
        phase_bounds = args.phase_bounds,
        isotropic=args.isotropic,
        snake_start = np.array([args.snake_x,args.snake_y,0])
    )
    print("Lift Bounds",args.lift_bounds)
    print("Phase Bounds",args.phase_bounds)
    print("Isotropic",args.isotropic)
    print("Case",args.case)
    return env
########### training and data info ###########
if __name__ == "__main__":
    TRAIN = False

    total_timesteps= 10e6 # 6e6
    SEED=0

    name = args.policy
    ent_coef = 0.0
    env_list = []

    # Use trained policy for the simulation.
    log_dir = "./log_" + name + "/"
    os.makedirs(log_dir, exist_ok=True)

    env = custom_env(TRAIN)
    model = PPO.load("policy-" + name)
    if args.policy_2 is not None:
        name_2 = args.policy_2
        model_2 = PPO.load("policy-" + name_2)
    
    obs,_ = env.reset()
    final_time = 100
    done = False
    score = 0
    
    toggle = 1.0
    learning_step = 0
    while not done:
        action, _states = model.predict(obs,deterministic=True)
        if ((learning_step>3) and (toggle<0.5) and (args.policy_2 is not None)):
            action_2, _states_2 = model_2.predict(obs,deterministic=True)
            action = action_2
        
        # implementation of head lifting for single mesh - asphalt debris case
        #if ((learning_step>5) and (toggle<0.75)):
        #    action[0] += 100.0

        #  implementation of head lifting for switch mesh  
        if ((learning_step>5) and (toggle<0.75) and (toggle>=0.5)):
            action[0] += 100.0
            
        if (toggle<0.5):
            sigma = 0.15
            amp = 1.0 + 3.0/(sigma*np.sqrt(2*np.pi))*np.exp(-0.5*((toggle-0.2)/sigma)**2)
            action[0] *= amp
                    
        obs, rewards, done,_, info = env.step(action)
        toggle = obs[-2]
        print(toggle)
        
        score += rewards
        learning_step += 1
        if info["ctime"] > final_time:
            break
    print("Final Score:", score)
    env.post_processing(
        filename_video="video-" + name +"_x_"+str(args.x)+"_y_"+str(args.y)+ ".mp4", SAVE_VIDEO=True, SAVE_DATA=True,
    )


