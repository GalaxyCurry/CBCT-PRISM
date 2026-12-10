import sys
import os
import time
import numpy as np
from leapctype import *
leapct = tomographicModels()
from leap_preprocessing_algorithms import *



numRows = 976
numCols = 976
numAngles = 412
pixelSize = 0.31
numX = numY = numZ = 512
voxelWidth = voxelHeight = 0.332
centerRow = centerCol = 0.5*(numRows-1)


leapct.set_conebeam(numAngles, numRows, numCols, pixelSize, pixelSize, centerRow, centerCol, leapct.setAngleArray(numAngles, 196.0), 700, 1400)
leapct.set_volume(numX, numY, numZ, voxelWidth=None, voxelHeight=None, offsetX=None, offsetY=None, offsetZ=None)

# Allocate space for the projections and the volume
g = leapct.allocateProjections()
f_true = leapct.allocateVolume()

# Specify simplified FORBILD head phantom
leapct.set_FORBILD(f_true,True)
leapct.project(g,f_true)

# Add noise to the data (just for demonstration purposes)
I_0 = 50000.0
g[:] = -np.log(np.random.poisson(I_0*np.exp(-g))/I_0)


whichMethod = 3

if whichMethod == 1:

    # 适合孤立坏像素
    ind = np.abs(np.random.normal(0,1,g.shape)) > 3.0
    g[ind] = 0.0

    # Perform median filter based outlier correction
    outlierCorrection(leapct,g)

    # Reconstruct the data
    f = leapct.allocateVolume()
    leapct.FBP(g,f)
elif whichMethod == 2:

    # 适合固定位置的死像素
    ind = np.abs(np.random.normal(0,1,(g.shape[1], g.shape[2]))) > 3.0
    g[:,ind] = 0.0
    
    # Correct for bad pixels
    badPixelMap = np.zeros((g.shape[1], g.shape[2]), dtype=np.float32)
    badPixelMap[ind] = 1.0
    badPixelCorrection(leapct, g, badPixelMap)
    
    # Reconstruct the data
    f = leapct.allocateVolume()
    leapct.FBP(g,f)
else:
    
    # 适合大区域坏像素或金属伪影
    ind = np.abs(np.random.normal(0,1,g.shape)) > 3.0
    g[ind] = 0.0
    
    #f = leapct.allocateVolume()
    #leapct.FBP(g,f)
    #leapct.display(f)

    
    # First identify the outliers/ bad pixels
    g_filtered = g.copy()
    g_filtered = outlierCorrection(leapct,g_filtered)
    W = g.copy()
    W[:] = 1.0
    W[np.abs(g-g_filtered)>0.5] = 0.0

    
    # Reconstruct the data with RWLS
    f = leapct.allocateVolume()
    leapct.RWLS(g, f, 50, None, W, True, True)
    
leapct.display(f)
