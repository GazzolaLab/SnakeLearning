import numpy as np
import random
from matplotlib import pyplot as plt

from shapely.geometry import Polygon, Point

boundary = [(1.3,-0.25),(1.6,-4.1),(0.3,-4.1),(-1.7,0.9)]

poly = Polygon(boundary)
min_x, min_y, max_x, max_y = poly.bounds

xp,yp = poly.exterior.xy
plt.plot(xp,yp)

for i in range(0,100):
	while True:
		random_point = Point([random.uniform(min_x, max_x), random.uniform(min_y, max_y)])
		if (random_point.within(poly)):
				point_in = random_point
				plt.scatter(point_in.x, point_in.y,color="red")
				break
		
#print(point_in.x,",",point_in.y)
plt.show()