import numpy as np 
from numba import njit
from tqdm import tqdm
import os
import sys



surface_model = open("model_original.obj", "r")
surface_model_text = surface_model.read()
surface_model.close()
file_object = open("model.obj","a")
texture = False

for line in surface_model_text.splitlines():
    if len(line)>0:
        if line[0] == 'v' and line[1] == 't':
            line_to_write = line[0:-2]
            file_object.writelines(line_to_write+"\n")
        elif line[0] == 'f':
            block_line = line[2:].split(" ")
            file_object.writelines("f "+str(block_line[0])+" "+str(block_line[1])+" "+str(block_line[2]))
            file_object.writelines("\n")
            file_object.writelines("f "+str(block_line[2])+" "+str(block_line[3])+" "+str(block_line[0]))
            file_object.writelines("\n")
        elif line[0] == 'u':
            file_object.writelines(line+"\n")
            texture = True
        else:
            file_object.writelines(line+"\n")
    
if not texture:
    file_object.writelines("usemtl texture")
    
file_object.close()

