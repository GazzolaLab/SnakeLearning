__doc__ = """This script is to train or run a policy for the snake reaching target problem."""
import os
import numpy as np
import sys

import argparse
import matplotlib
import matplotlib.pyplot as plt

import gymnasium as gym

# Import stable baseline
from stable_baselines3 import PPO

# Import simulation environment
from set_environment_plain import Environment


class Store_as_array(argparse._StoreAction):
    def __call__(self, parser, namespace, values, option_string=None):
        values = np.array(values)
        return super().__call__(parser, namespace, values, option_string)

parser = argparse.ArgumentParser(description='Parses policy and normal vector')
parser.add_argument('--policy', type=str,help='policy name',required=True)
parser.add_argument('--target_position', action=Store_as_array, type=float, nargs='+',
 help='target position vector, format --target_position X.X X.X', required=True)
args = parser.parse_args()
target_position = args.target_position
policy = args.policy
print("Target Position",target_position,"Policy Name",policy)

########### environment info ###########
def custom_env(TRAIN,x,y):
    mode = 1
    # Set simulation final time
    final_time = 30
    # target position  -- height of the target equals to snake radius 
    target_position = [x,y, 0.0]
    # learning step skip
    # 1st 1e2
    # 2nd 20
    num_steps_per_update = 4000

    sim_dt = 5.0e-4

    # try this number first, otherwise = 0.01
    max_rate_of_change_of_activation = np.infty
    print("rate of change", max_rate_of_change_of_activation)

    env = Environment(
    final_time=final_time,
    num_steps_per_update=num_steps_per_update,
    COLLECT_DATA_FOR_POSTPROCESSING=not TRAIN,
    target_position=target_position,
    FPF_OPTION=True,
    FPF_COLLECT_DATA=not TRAIN, 
    USE_OBJ_PLANE=True,
    E=1e6,
    sim_dt=sim_dt,
    n_elem=50,
    damping_constant=1e-1,
    mode=mode,
    plane_normal = np.array([0.0,0.0,1.0]),
    boundary=[(1.3,-0.25),(1.6,-4.1),(0.3,-4.1),(-1.7,0.9)],      #corners of polygon
    max_rate_of_change_of_activation=max_rate_of_change_of_activation,
    )
    return env
########### training and data info ###########


if __name__ == "__main__":
    TRAIN = False

    total_timesteps= 1e6 # 6e6
    SEED=0
    timesteps_per_batch= 1024  #32000

    # name = 'PPO2_snake_num_updates-4000-anisotropic(2)-0-degrees'
    identifer = policy + "-" + str(timesteps_per_batch)


    # Use trained policy for the simulation.
    log_dir = "./log_" + identifer + "/"
    os.makedirs(log_dir, exist_ok=True)
    mode = 2
    final_time = 30
    model = PPO.load("policy-" + identifer)


    env = custom_env(TRAIN,target_position[0],target_position[1])
    obs,_ = env.reset()
    done = False
    score = 0
    while not done:
        action, _states = model.predict(obs,deterministic=True)
        obs, rewards, done,_, info = env.step(action)
#            print(info)
        score += rewards
        if info["ctime"] > final_time:
            break
    print("Final Score:", score)

    env.post_processing(
        filename_video="video-obj-" + identifer + ".mp4", SAVE_VIDEO=True, SAVE_DATA=True,
    )

