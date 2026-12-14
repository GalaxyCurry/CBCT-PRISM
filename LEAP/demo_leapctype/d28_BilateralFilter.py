import sys
import os
import time
import numpy as np
from leapctype import *
leapct = tomographicModels()
sys.path.append(r'./LEAP/utils')
from generateDictionary import *


numRows = 976
numCols = 976
numAngles = 412
pixelSize = 0.31
numX = numY = numZ = 512
voxelWidth = voxelHeight = 0.332

centerRow = 0.5*(numRows-1)
centerCol = 0.5*(numCols-1)
leapct.set_conebeam(numAngles, numRows, numCols, pixelSize, pixelSize, centerRow, centerCol, leapct.setAngleArray(numAngles, 196.0), 1100, 1400)
#leapct.rotate_detector(1.0)

# Set the volume parameters.
#leapct.set_default_volume()
leapct.set_volume(numX, numY, numZ, voxelWidth=voxelWidth, voxelHeight=voxelHeight, offsetX=None, offsetY=None, offsetZ=None)

# Trouble-Shooting Functions
leapct.print_parameters()

g = leapct.allocateProjections() # shape is numAngles, numRows, numCols
f = leapct.allocateVolume() # shape is numZ, numY, numX

leapct.set_FORBILD(f,True)
#leapct.display(f)



leapct.project(g,f)
#leapct.display(g)

# Add noise to the data (just for demonstration purposes)
I_0 = 10000.0
t = np.random.poisson(I_0*np.exp(-g))
t[t<1.0] = 1.0
g[:] = -np.log(t/I_0)

# Reset the volume array to zero, otherwise iterative reconstruction algorithm will start their iterations
# with the true result which is cheating
f[:] = 0.0

leapct.FBP(g,f)

f_0 = f.copy()

#leapct.BilateralFilter(f, 4, 0.02)

# One can also perform a Scaled BLF
# Here the volume used to calculate the intensity window weight is the original
# volume blurred by a low pass filter of FWHM 2 voxels
# This method usually works better than the standard BLF especially when
# the original image has very high noise, but uses 50% more memory
leapct.BilateralFilter(f, 4, 0.02, 2.0)


# Display the result
f_0_slice = np.squeeze(f_0[f.shape[0]//2,:,:])
f_slice = np.squeeze(f[f.shape[0]//2,:,:])
I = np.concatenate((f_0_slice, f_slice),axis=1)
I[I<0.0] = 0.0
I[I>0.04] = 0.04
import matplotlib.pyplot as plt
plt.imshow(I, cmap='gray')
plt.show()
