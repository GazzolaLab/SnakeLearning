__doc__ = """This script is to train or run a policy for the snake reaching target problem."""
import os
import numpy as np

import argparse
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description='Parses policy and normal vector')
parser.add_argument('--policy', type=str,help='policy name',required=True)
parser.add_argument('--n_grid', type=int,help='Number of grid divisions',required=True)
parser.add_argument('--case', type=int,required=True)
parser.add_argument('--distance', type=int,required=True)
args = parser.parse_args()

if __name__ == "__main__":
    distance  = args.distance
    multiprocess = True
    case = args.case
    policy = args.policy
    log_dir = "./log_" + policy + "/"

    data = np.load(
        os.path.join(log_dir,  policy+"-n_grid-"+str(args.n_grid)+".npz")
    )
    if multiprocess:
        x_subranges = data["x"]/0.8
        y_subranges = data["y"]/0.8
        reachability_uncombined = data["reachability"]
        final_distance_to_target_uncombined = data["final_distance_to_target"]
        time_to_target_uncombinded = data["time_to_target"]
        n_blocks = int(np.sqrt(reachability_uncombined.shape[0]))
        block_size = reachability_uncombined.shape[1]
        dim =  n_blocks*block_size
        x = np.zeros((dim,dim))
        y = np.zeros((dim,dim))
        reachability = np.zeros((dim,dim))
        final_distance_to_target = np.zeros((dim,dim))
        time_to_target = np.zeros((dim,dim))
        for i in range(n_blocks):
            for j in range(n_blocks):
                x[i*block_size:(i+1)*block_size,j*block_size:(j+1)*block_size] = x_subranges[n_blocks*i+j,:,:]
                y[i*block_size:(i+1)*block_size,j*block_size:(j+1)*block_size] = y_subranges[n_blocks*i+j,:,:]
                reachability[i*block_size:(i+1)*block_size,j*block_size:(j+1)*block_size] = reachability_uncombined[n_blocks*i+j,:,:]
                final_distance_to_target[i*block_size:(i+1)*block_size,j*block_size:(j+1)*block_size]  = final_distance_to_target_uncombined[n_blocks*i+j,:,:]
                time_to_target[i*block_size:(i+1)*block_size,j*block_size:(j+1)*block_size] = time_to_target_uncombinded[n_blocks*i+j,:,:]
    else:
        x = data["x"]/0.8
        y = data["y"]/0.8
        reachability= data["reachability"]
        final_distance_to_target = data["final_distance_to_target"]
        time_to_target = data["time_to_target"]

    cmap = plt.colormaps['viridis_r'].with_extremes(under="yellow", over='#440154ff')
    if multiprocess:
        if distance:
            cs = plt.contourf(x,y,final_distance_to_target*3.0, levels=[0.2,0.4,0.6,0.8,1.0],cmap = cmap,extend='both',)
            plt.title("Final Distance from Head to Target (Snake Lengths)")
        else:
            # for x,y,z in zip(x_subranges,y_subranges,time_to_target):
            cs = plt.contourf(x,y,time_to_target, levels=[10,15,20,25,30],cmap = cmap,extend='both',)
            plt.title("Time for Head to Reach Target (Seconds)")
    else:
        if distance:
            z = final_distance_to_target*3.0
            cs = plt.contourf(x,y,z, levels=[0.2,0.4,0.6,0.8,1.0],cmap = cmap,extend='both',)
            plt.title("Final Distance from Head to Target (Snake Lengths)")
        else:
            z = time_to_target
            cs = plt.contourf(x,y,z, levels=[10,15,20,25,30],cmap = cmap,extend='both',)
            plt.title("Time for Head to Reach Target (Seconds)")

    plt.plot([0, 0], [0, -1], '-r', label = "Snake Start")
    if case == 2:
        theta_left = 5*np.pi/180
        theta_right = 15*np.pi/180
        theta_front = 10*np.pi/180
        theta_back = 10*np.pi/180
        plt.plot([-1, -1], [-2, 0], '--r',linewidth = 2)
        plt.plot([1, 1], [-2, 0], '--r',linewidth = 2)
        plt.plot([-1, 1], [0, 0], '--r',linewidth = 2)
        plt.plot([-1, 1], [-2, -2], '--r',linewidth = 2)
        plt.plot([1, 3.5], [0, (np.tan(theta_right)/np.tan(theta_front))*2.5], '--r',linewidth = 2)
        plt.plot([1, 3.5], [-2, -2-(np.tan(theta_right)/np.tan(theta_back))*2.5], '--r',linewidth = 2)
        plt.plot([-1, -3.5], [0, (np.tan(theta_left)/np.tan(theta_front))*2.5], '--r',linewidth = 2)
        plt.plot([-1, -3.5], [-2, -2-(np.tan(theta_left)/np.tan(theta_back))*2.5], '--r',linewidth = 2)
        plt.text(0, 2, '10$^\circ$', horizontalalignment='center',verticalalignment='center',fontsize = "large", color = "red")
        plt.text(0, -3.2, '10$^\circ$', horizontalalignment='center',verticalalignment='center',fontsize = "large", color = "red")
        plt.text(3, -1, '15$^\circ$', horizontalalignment='center',verticalalignment='center',fontsize = "large", color = "red")
        plt.text(-3, -1, '5$^\circ$', horizontalalignment='center',verticalalignment='center',fontsize = "large", color = "red")
    elif case == 3:
        ax = plt.gca()
        ax.add_patch(plt.Circle((0, -1), 0.8*2*2, color='r',fill=False,lw=3,ls="--"))
    plt.legend()
    plt.xlabel("Distance in Snake Lengths")
    plt.xlim(-3.5,3.5)
    plt.ylim(-3.5,3.5)
    
    # plt.clabel(cs, fmt='%d', colors='k', fontsize=14)
    plt.colorbar(cs)
    cs.changed()
    plt.show()