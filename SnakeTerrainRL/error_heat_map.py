__doc__ = """This script is to generate a heat map for a policy"""
import os
import numpy as np

import argparse

# Import stable baseline
from stable_baselines3 import PPO
from gymnasium.utils import seeding
import multiprocess



# Import simulation environment
from set_environment import Environment

class Store_as_array(argparse._StoreAction):
    def __call__(self, parser, namespace, values, option_string=None):
        values = np.array(values)
        return super().__call__(parser, namespace, values, option_string)

parser = argparse.ArgumentParser(description='Parses policy and normal vector')
parser.add_argument('--policy', type=str,help='policy name',required=True)
parser.add_argument('--n_grid', type=int,help='Number of grid divisions',required=True)
parser.add_argument('--case', type=int,required=True)
parser.add_argument('--isotropic', action='store_true')
parser.add_argument('--an-isotropic', dest='feature', action='store_false')
parser.set_defaults(isotropic=False)
parser.add_argument('--lift_bounds', action=Store_as_array, type=float, nargs='+',
 help='lift_bounds, format --lift_bounds lower_bound upper_bound', required=True)

parser.add_argument('--phase_bounds', action=Store_as_array, type=float, nargs='+',
 help='phase_bounds, format --phase_bounds lower_bound upper_bound', required=True)
parser.add_argument(
    "--num_cpu", type=int, required=True
)
args = parser.parse_args()
n_grid = args.n_grid
policy = args.policy
print("Policy Name",policy,"Number of Grid Divisions",n_grid)

########### environment info ###########
def custom_env(TRAIN,x,y):
    case = args.case
    # Set simulation final time
    final_time = 30
    # target position  -- height of the target equals to snake radius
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
    print(target_position)
    # learning step skip
    # 1st 1e2
    # 2nd 20
    num_steps_per_update = 2000

    sim_dt = 5.0e-4

    # try this number first, otherwise = 0.01
    _np_random, seed = seeding.np_random(0)
    max_rate_of_change_of_activation = np.infty
    print("rate of change", max_rate_of_change_of_activation)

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
    boundary=[(1.3,-0.25),(1.6,-4.1),(0.3,-4.1),(-1.7,0.9)],      #corners of polygon
    max_rate_of_change_of_activation=max_rate_of_change_of_activation,
    rand_gen = _np_random,
    fixed_target = True,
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
def blockshaped(arr, nrows, ncols):
    """
    Return an array of shape (n, nrows, ncols) where
    n * nrows * ncols = arr.size

    If arr is a 2D array, the returned array should look like n subblocks with
    each subblock preserving the "physical" layout of arr.
    """
    h, w = arr.shape
    assert h % nrows == 0, f"{h} rows is not evenly divisible by {nrows}"
    assert w % ncols == 0, f"{w} cols is not evenly divisible by {ncols}"
    return (arr.reshape(h//nrows, nrows, -1, ncols)
               .swapaxes(1,2)
               .reshape(-1, nrows, ncols))

if __name__ == "__main__":
    TRAIN = False
    n_cpus = args.num_cpu
    pool = multiprocess.Pool(n_cpus)
    name = args.policy
    snake_length = 0.8
    y_range, x_range = np.meshgrid(np.linspace(-3*snake_length, 3*snake_length, n_grid), np.linspace(-3*snake_length, 3*snake_length, n_grid))


    # Use trained policy for the simulation.
    log_dir = "./log_" + name + "/"
    os.makedirs(log_dir, exist_ok=True)
    
    model = PPO.load("policy-" + name)
    divide_value = int(np.sqrt(n_cpus))
    x_subranges = blockshaped(x_range, n_grid//divide_value, n_grid//divide_value)
    y_subranges = blockshaped(y_range, n_grid//divide_value, n_grid//divide_value)
    models = []
    for i in range(n_cpus):
        models.append(model)
    input = zip(x_subranges,y_subranges,models)
    
    def heat_map(x_range,y_range,model):
        final_time = 30
        reachability = np.empty((len(x_range),len(y_range)))
        final_distance_to_target = np.empty((len(x_range),len(y_range)))
        time_to_target = np.empty((len(x_range),len(y_range)))
        for i in range(x_range.shape[0]):
            for j in range(x_range.shape[1]):
                print(i,j,x_range[i,j],y_range[i,j])
                env = custom_env(TRAIN,x_range[i,j],y_range[i,j])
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
                reachability[i,j] = done
                final_distance_to_target[i,j] = obs[0]
                time_to_target[i,j] = info["ctime"]
        return reachability,final_distance_to_target,time_to_target


    results = pool.starmap(heat_map, input)
    pool.terminate()
    reachability = []
    final_distance_to_target = []
    time_to_target = []
    for result in results:
        reachability.append(result[0])
        final_distance_to_target.append(result[1])
        time_to_target.append(result[2])

    np.savez(
        os.path.join(log_dir, name+"-n_grid-"+str(n_grid)+".npz"),
        x=x_subranges,
        y=y_subranges,
        reachability=reachability,
        final_distance_to_target = final_distance_to_target,
        time_to_target = time_to_target,
    )

