import sys
import os
import time
import numpy as np
from leapctype import *
leapct = tomographicModels()
from leap_preprocessing_algorithms import *

'''
This demo script shows how LEAP can be used to model and deconvole detector blur.  Flat panel x-ray detectors
have a point spread function (psf) with very long tails.  The strength of this blur usually gets worse with higher energies.
If not correct for, this blur can cause reconstruction artifacts similar to those caused by beam hardening or scatter.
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




# Set Blur Kernel: a typical detector psf
N_H1 = leapct.optimalFFTsize(2*numRows)
N_H2 = leapct.optimalFFTsize(2*numCols)
y = (np.array(range(N_H1), dtype=np.float32)-N_H1//2)
y = y / np.max(y)
x = (np.array(range(N_H2), dtype=np.float32)-N_H2//2)
x = x / np.max(x)
y,x = np.meshgrid(y,x, indexing='ij')

c = 9.0
b = (c+1.0-0.5*(1.0+c))/c

H = (1.0-b)+b/(1.0+c*np.sqrt(x**2+y**2))
H = np.fft.fftshift(H)


leapct.print_parameters()


# Allocate space for the projections and the volume
g = leapct.allocateProjections()
f = leapct.allocateVolume()

leapct.set_FORBILD(f,True)
leapct.project(g,f)
#leapct.display(g)


# Add noise to the data (just for demonstration purposes)
I_0 = 50000.0
g[:] = -np.log(np.random.poisson(I_0*np.exp(-g))/I_0)


# Apply Detector Blur
g = leapct.transmission_filter(g, H, True)

# Deconvolve Detector Blur
# We implement two different methods to choose
detectorDeblur_FourierDeconv(leapct, g, H, WienerParam=0.0, isAttenuationData=True)
#detectorDeblur_RichardsonLucy(leapct, g, H, numIter=10, isAttenuationData=True)



leapct.FBP(g,f)
leapct.display(f)
