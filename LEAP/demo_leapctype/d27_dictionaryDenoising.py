import sys
import os
import time
import numpy as np
from leapctype import *
leapct = tomographicModels()
sys.path.append(r'./LEAP/utils')
from generateDictionary import *

'''
This sample script demonstrates how one can perform dictionary denoising.
The dictionary elements must be 3D numpy arrays.  2D dictionary elements are possible
by making one of the three dimensions be of size 1
We provide some sample dictionaries, but you can supply your own dictionary.
The dictionaries we currently supply are complete (not overcomplete) and we are working on good
overcomplete dictionaries which we will include in future releases.
If the dictionary is complete and orthonormal, the algorithm runs about 2-8 times faster.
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
#leapct.rotate_detector(1.0)

# Set the volume parameters.
#leapct.set_default_volume()
leapct.set_volume(numX, numY, numZ, voxelWidth=voxelWidth, voxelHeight=voxelHeight, offsetX=None, offsetY=None, offsetZ=None)

# Trouble-Shooting Functions
leapct.print_parameters()

g = leapct.allocateProjections() # shape is numAngles, numRows, numCols
f = leapct.allocateVolume() # shape is numZ, numY, numX

leapct.set_FORBILD(f,True)

leapct.project(g,f)

# Add noise to the data (just for demonstration purposes)
I_0 = 10000.0
t = np.random.poisson(I_0*np.exp(-g))
t[t<1.0] = 1.0
g[:] = -np.log(t/I_0)

# Reset the volume array to zero, otherwise iterative reconstruction algorithm will start their iterations
# with the true result which is cheating
f[:] = 0.0

# Reconstruct the data
leapct.FBP(g,f)

#D = generateRidgeletDictionary(8) # This one does not work so well and needs improvement
#D = generateDCTDictionary(8)
#D = generateDCTDictionary(4,True)
#D = generateLegendreDictionary(8)
D = generateLegendreDictionary(4,True)


# Run Dictionary Denoising
f_0 = f.copy()
#leapct.DictionaryDenoising(f, D, 12, 0.0002)
#leapct.DictionaryDenoising(f, D, 12, 0.002)
leapct.DictionaryDenoising(f, D, 4, 0.002)
#leapct.DictionaryDenoising(f, D, 12, 0.002)



# Display a slice before and after the dictionary denoising
f_0_slice = np.squeeze(f_0[f.shape[0]//2,:,:])
f_slice = np.squeeze(f[f.shape[0]//2,:,:])
I = np.concatenate((f_0_slice, f_slice),axis=1)
I[I<0.0] = 0.0
I[I>0.04] = 0.04

import matplotlib.pyplot as plt
plt.imshow(I, cmap='gray')
plt.show()

