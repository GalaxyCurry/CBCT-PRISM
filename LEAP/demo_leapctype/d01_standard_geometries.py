import sys
import os
import time
import numpy as np
from leapctype import *
leapct = tomographicModels()
leapct.about()




numCols = 512
numAngles = 2*2*int(360*numCols/1024)
pixelSize = 0.65*512/numCols

# Set the number of detector rows
numRows = numCols

leapct.set_conebeam(numAngles, numRows, numCols, pixelSize, pixelSize, 0.5*(numRows-1), 0.5*(numCols-1), leapct.setAngleArray(numAngles, 360.0), 1100, 1400)
#leapct.rotate_detector(1.0)

# Set the volume parameters.
leapct.set_default_volume()
#leapct.set_volume(numX, numY, numZ, voxelWidth=None, voxelHeight=None, offsetX=None, offsetY=None, offsetZ=None):

#leapct.set_diameterFOV(d)

# Trouble-Shooting Functions
leapct.print_parameters()

# Set the backprojector model, 'SF' (the default setting), is more accurate, but 'VD' is faster
#leapct.set_projector('VD')

# Allocate space for the projections and the volume
# You don't have to use these functions; they are provided just for convenience
# All you need is for the data to be C contiguous float32 arrays with the right dimensions
g = leapct.allocate_projections() # shape is numAngles, numRows, numCols
f = leapct.allocate_volume() # shape is numZ, numY, numX

# Specify simplified FORBILD head phantom
# One could easily do this in Python, but Python is soooooo slow for these types of operations,
# so we implemented this feature with multi-threaded C++
leapct.set_FORBILD(f,True)
#leapct.display(f)


# "Simulate" projection data
leapct.project(g,f)
leapct.display(g)

# Add noise to the data (just for demonstration purposes)
I_0 = 50000.0
g[:] = -np.log(np.random.poisson(I_0*np.exp(-g))/I_0)

# Reset the volume array to zero, otherwise iterative reconstruction algorithm will start their iterations
# with the true result which is cheating
f[:] = 0.0

# Reconstruct the data
# Below you will see many different reconstruction algorithms that LEAP has available, but are commented out
# In these examples we provide some but not all of the possible reconstruction algorithm parameters, but please
# check the comments for each function in leapctype.py for a description of their arguments
# Also note that algorithm can be run in series.  For example, if you first perform an FBP reconstruction
# and then an iterative reconstruction, like RWLS, then the iterative reconstruction will start with the FBP reconstruction
# this trick can be used to accelerate an iterative reconstruction algorithm
# If you want an iterative reconstruction to start from scratch, just initialize it with zeros
#leapct.backproject(g,f)
leapct.FBP(g,f)
#leapct.inconsistencyReconstruction(g,f)
#leapct.print_cost = True
filters = filterSequence(1.0e0) # filter strength argument must be turned to your specific application
filters.append(TV(leapct, delta=0.02/20.0)) # the delta argument must be turned to your specific application
#leapct.ASDPOCS(g,f,10,10,1,filters)
#leapct.SART(g,f,10,10)
#leapct.OSEM(g,f,10,10)
#leapct.LS(g,f,50,'SQS')
#leapct.RWLS(g,f,50,filters,None,'SQS')
#leapct.RDLS(g,f,50,filters,1.0,True,1)
#leapct.MLTR(g,f,10,10,filters)

leapct.display(f)

