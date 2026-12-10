import sys
import os
import time
import numpy as np
from leapctype import *
leapct = tomographicModels()
from leap_preprocessing_algorithms import *

'''
The script demonstrates two different methods to mitigate ring artifacts in reconstructions
'''

numRows = 976
numCols = 976
numAngles = 412
pixelSize = 0.31
numX = numY = numZ = 512
voxelWidth = voxelHeight = 0.332



centerRow = 0.5*(numRows-1)
centerCol = 0.5*(numCols-1)
leapct.set_conebeam(numAngles, numRows, numCols, pixelSize, pixelSize, centerRow, centerCol, leapct.setAngleArray(numAngles, 196.0), 700, 1400)
leapct.set_volume(numX, numY, numZ, voxelWidth=voxelWidth, voxelHeight=voxelHeight, offsetX=None, offsetY=None, offsetZ=None)


# Allocate space for the projections and the volume
g = leapct.allocateProjections()
f_true = leapct.allocateVolume()


leapct.set_FORBILD(f_true,True)
leapct.project(g,f_true)

#leapct.FBP(g,f_true)
#leapct.display(f_true)


# Add random detector gain to each pixel which will create ring artifacts in the reconstruction
detectorGain = np.random.uniform(1.0-0.04,1.0+0.04,(numRows,numCols))
g[:] = g[:] - np.log(detectorGain[None,:,:])

# Add noise to the data (just for demonstration purposes)
I_0 = 50000.0
g[:] = -np.log(np.random.poisson(I_0*np.exp(-g))/I_0)


# Perform ring removal
# Below are two different algorithms to try.  They are both good at removal ring artifacts, but
# the one called ringRemoval_fast sometimes creates new ring artifacts.
# The called ringRemoval is slower, but it is more robust
ringRemoval_fast(leapct, g, 1.0-0.99, 1.0e3, 30, 0.05)
#ringRemoval_median(leapct, g, threshold=0.0, windowSize=7, numIter=1)
#ringRemoval(leapct, g, 1.0-0.99, 1.0e1, 30, 0.05)


# Reconstruct the data
f = leapct.allocateVolume()
leapct.FBP(g,f)
leapct.display(f)

