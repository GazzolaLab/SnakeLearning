__doc__ = """This script is to train or run a policy for the snake reaching target problem."""
import os
import numpy as np

import argparse
import matplotlib.pyplot as plt

# Import stable baseline
from stable_baselines3.common.monitor import load_results
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv,VecMonitor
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
parser.add_argument('--lift_bounds', action=Store_as_array, type=float, nargs='+',
 help='lift_bounds, format --lift_bounds lower_bound upper_bound', required=True)

parser.add_argument('--phase_bounds', action=Store_as_array, type=float, nargs='+',
 help='phase_bounds, format --phase_bounds lower_bound upper_bound', required=True)

parser.add_argument(
    "--batch_size", type=int, required=True
)
parser.add_argument(
    "--case", type=int, required=True
)
parser.add_argument(
    "--num_cpu", type=int, required=True
)
parser.add_argument('--isotropic', action='store_true')
parser.add_argument('--an-isotropic', dest='feature', action='store_false')
parser.set_defaults(isotropic=False)
args = parser.parse_args()

########### environment info ###########
def custom_env(TRAIN,i):
    case = args.case
    # Set simulation final time
    final_time = 30
    # target position  -- height of the target equals to snake radius 
    target_position = [0.0,0.0,0.0]
    _np_random, seed = seeding.np_random(i)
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
        lift_bounds = args.lift_bounds,
        phase_bounds = args.phase_bounds,
        isotropic=args.isotropic,
    )
    print("Lift Bounds",args.lift_bounds)
    print("Phase Bounds",args.phase_bounds)
    print("Isotropic",args.isotropic)
    print("Case",args.case)
    return env

########### training and data info ###########
if __name__ == "__main__":
    TRAIN = True

    total_timesteps= 10e6
    SEED=0
    timesteps_per_batch= args.batch_size  #32000
    identifer = "PPO2-batchsize_{0}-case_{1}-isotropic_{2}-liftBounds_{3}n{4}-phaseBounds_{5}n{6}".format(args.batch_size,args.case,args.isotropic,args.lift_bounds[0],args.lift_bounds[1],args.phase_bounds[0],args.phase_bounds[1])
    ent_coef = 0.0
    env_list = []
    n_save = 10 #save ten time during the learning


    if TRAIN:
        import os.path
        print(os.getcwd() + "/" +"policy-" + identifer + ".zip")
        if not os.path.isfile(os.getcwd() + "/" + "policy-" + identifer + ".zip"):
            print("No policy with given name was found, running new learning")
            num_cpu = args.num_cpu
            log_dir = "./log_" + identifer + "/"
            os.makedirs(log_dir, exist_ok=True)
            idx = range(num_cpu)
            def_list = []
            for j in range(num_cpu):
                env_list.append(lambda:custom_env(TRAIN,j))
            env_fn_list = VecMonitor(SubprocVecEnv(env_list),log_dir)
            model = PPO("MlpPolicy", env=env_fn_list, verbose=1, seed=0,batch_size=timesteps_per_batch, ent_coef = ent_coef,tensorboard_log=f"tb_log/{log_dir}") #n_steps=int(timesteps_per_batch/num_cpu))
            for i in range(n_save):
                try:
                    model.learn(total_timesteps=int(total_timesteps/n_save))
                    model.save("policy-" + identifer+ "_"+str(i+1)+"m")
                    print("Learning finished, model saved")
                except:
                    model.save("policy-" + identifer + "_stopped_between"+str(i+1)+"m_and_"+str(i+2)+"m")
                    print("Learning Interrupted, model saved")
        else:
            k = np.random.randint(0,1000)
            print("A policy with given name was found, continuing learning")
            num_cpu = args.num_cpu
            log_dir = "./log_" + identifer + "/"
            os.makedirs(log_dir, exist_ok=True)
            idx = range(num_cpu)
            def_list = []
            for j in range(num_cpu):
                env_list.append(lambda:custom_env(TRAIN,j+k))
            env_fn_list = VecMonitor(SubprocVecEnv(env_list),log_dir)
            model = PPO.load("policy-" + identifer)
            model.set_env(env_fn_list)
            try:
                model.learn(total_timesteps=int(total_timesteps))
                model.save("policy-" + identifer)
                print("Learning finished, model saved")
            except:
                model.save("policy-" + identifer)
                print("Learning Interrupted, model saved")
            

    else:
        # Use trained policy for the simulation.
        log_dir = "./log_" + identifer + "/"
        os.makedirs(log_dir, exist_ok=True)
        mode = 2

        env = custom_env(TRAIN)
        model = PPO.load("policy-" + identifer)
        obs,_ = env.reset()
        final_time = 30
        done = False
        score = 0
        
        while not done:
            action, _states = model.predict(obs,deterministic=True)
            obs, rewards, done,_, info = env.step(action)
            score += rewards
            if info["ctime"] > final_time:
                break
        print("Final Score:", score)
        env.post_processing(
            filename_video="video-" + identifer + ".mp4", SAVE_VIDEO=True, SAVE_DATA=True,
        )

