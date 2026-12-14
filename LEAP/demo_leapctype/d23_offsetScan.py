import sys
import os
import time
import numpy as np
from leapctype import *
leapct = tomographicModels()
sys.path.append(r'./LEAP/src')

'''
This script demonstrates how to perform an FBP reconstruction where the projections are truncated
on either the left or the right side (i.e., the object extends past the detector on the left or right side)
In this case, you should use the command: leapct.set_offsetScan(True)

This can happen if the detector is shifted horizontally (do this with the centerCol parameter) and/or
the source is shifted horizontally (do this with the tau parameter).

This is sometimes refered to as a half-fan or half-cone or half-scan.

Sometimes this is not on purpose, but in most cases this is done deliberately because it enables one
to nearly double the diameter of the field of view which is needed for large objects.

'''


numRows = 976
numCols = 976
numAngles = 412
pixelSize = 0.31
numX = numY = numZ = 512
voxelWidth = voxelHeight = 0.332


centerRow = 0.5*(numRows-1)
centerCol = 0.5*(numCols-1) + 300
leapct.set_conebeam(numAngles, numRows, numCols, pixelSize, pixelSize, centerRow, centerCol, leapct.setAngleArray(numAngles, 360.0), 1100, 1400)
# 需要探究一下为什么扫描角度不同差这麽多
#leapct.set_conebeam(numAngles, numRows, numCols, pixelSize, pixelSize, centerRow, centerCol, leapct.setAngleArray(numAngles, 196.0), 1100, 1400)

# Set the offsetScan flag to True
# This needs to be done after the geometry is set
# If you plan on setting the volume with the set_default_volume command, please set this flag first
# Setting this flag will automatically enlarge the circular field of view window
leapct.set_offsetScan(True)

# Set the volume parameters.
leapct.set_volume(numX, numY, numZ, voxelWidth=voxelWidth, voxelHeight=voxelHeight, offsetX=None, offsetY=None, offsetZ=None)


# Trouble-Shooting Functions
leapct.print_parameters()

# Allocate space for the projections and the volume
g = leapct.allocateProjections()
f = leapct.allocateVolume()

leapct.set_FORBILD(f,True)

leapct.project(g,f)
leapct.display(g)

I_0 = 50000.0
g[:] = -np.log(np.random.poisson(I_0*np.exp(-g))/I_0)

# Reconstruct the data
leapct.FBP(g,f)
#leapct.backproject(g,f)


# Post Reconstruction Smoothing (optional)
#leapct.diffuse(f,0.02/20.0,4)
#leapct.MedianFilter(f)
#leapct.BlurFilter(f,2.0)

leapct.display(f)
