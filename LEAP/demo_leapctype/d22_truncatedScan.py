import sys
import os
import time
import numpy as np
from leapctype import *
leapct = tomographicModels()


'''
This script demonstrates how to perform an FBP reconstruction where the projections are truncated
on both the left and right side (i.e., the object extends past the detector on the left and right sides)
In this case, you should use the command: leapct.set_truncatedScan(True)
which uses extrapolation of the signal instead of zero-padding when applying the ramp filter
this reduces cupping artifacts and other truncation artifacts
'''


numRows = 976
numCols = 976
numCols = numCols - int(80.0*numCols/512.0)
numAngles = 412
pixelSize = 0.31
numX = numY = numZ = 512
voxelWidth = voxelHeight = 0.332
d = 100.0



centerRow = 0.5*(numRows-1)
centerCol = 0.5*(numCols-1)
leapct.set_conebeam(numAngles, numRows, numCols, pixelSize, pixelSize, centerRow, centerCol, leapct.setAngleArray(numAngles, 360.0), 1100, 1400)

# Set the volume parameters.
#leapct.set_default_volume()
leapct.set_volume(numX, numY, numZ, voxelWidth=voxelWidth, voxelHeight=voxelHeight, offsetX=None, offsetY=None, offsetZ=None)
leapct.set_diameterFOV(262.0)
leapct.set_truncatedScan(True) 

leapct.print_parameters()

# Allocate space for the projections and the volume
g = leapct.allocateProjections()
f = leapct.allocateVolume()

leapct.set_FORBILD(f,True)
leapct.project(g,f)


# Add noise to the data (just for demonstration purposes)
I_0 = 50000.0
g[:] = -np.log(np.random.poisson(I_0*np.exp(-g))/I_0)


# Reconstruct the data

leapct.FBP(g,f)
# For truncated scans, there are a lot of negative values, so we'll remove them
f[f<0.0] = 0.0

# Post Reconstruction Smoothing (optional)
#leapct.diffuse(f,0.02/20.0,4)
#leapct.MedianFilter(f)
#leapct.BlurFilter(f,2.0)

leapct.display(f)
