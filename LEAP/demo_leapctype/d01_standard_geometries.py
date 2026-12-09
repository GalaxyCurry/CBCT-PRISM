import sys
import os
import time
import numpy as np
from leapctype import *
leapct = tomographicModels()




numRows = 976
numCols = 976
numAngles = 412
pixelSize = 0.31
numX = numY = numZ = 512
voxelWidth = voxelHeight = 0.332
d = 100.0



centerRow = 0.5*(numRows-1) - 3.25
centerCol = 0.5*(numCols-1) + 5.75
leapct.set_conebeam(numAngles, numRows, numCols, pixelSize, pixelSize, centerRow, centerCol, leapct.setAngleArray(numAngles, 360.0), 1100, 1400)

#centerRow = 0.5*(numRows-1)
#centerCol = 0.5*(numCols-1)
#leapct.set_conebeam(numAngles, numRows, numCols, pixelSize, pixelSize, centerRow, centerCol, leapct.setAngleArray(numAngles, 196.0), 700, 1400)
#leapct.rotate_detector(1.0)

# Set the volume parameters.
#leapct.set_default_volume()
leapct.set_volume(numX, numY, numZ, voxelWidth=voxelWidth, voxelHeight=voxelHeight, offsetX=None, offsetY=None, offsetZ=None)
#leapct.set_diameterFOV(d)
#leapct.set_diameterFOV(leapct.get_numX()*leapct.get_voxelWidth())

leapct.print_parameters()

# Set the backprojector model, 'SF' (the default setting), is more accurate, but 'VD' is faster
#leapct.set_projector('VD')

# Allocate space for the projections and the volume
# You don't have to use these functions; they are provided just for convenience
# All you need is for the data to be C contiguous float32 arrays with the right dimensions
g = leapct.allocate_projections() # shape is numAngles, numRows, numCols
f = leapct.allocate_volume() # shape is numZ, numY, numX

# Specify simplified FORBILD head phantom
####################################### 体素化需要传入参数
leapct.set_FORBILD(f,True) 
####################################### 缺少此函数需要补充上
#leapct.addObject(None, 4, np.array([0.0, 0.0, 0.0]), 120.0*np.array([1.0, 1.0, 1.0]), 0.02, None, None, 1) 
leapct.project(g,f)
#leapct.display(g)
####################################### 解析射线追踪算法不传参数，负责对由几何基元（椭球、平行六面体、圆柱、圆锥）组成的 phantom，逐射线解析计算线积分 并支持射线过采样 + 透射域平均来建模部分体积效应。用解析方法模拟 CT 数据
#leapct.set_FORBILD() 
####################################### 缺少此函数需要补充上
#leapct.addObject(None, 4, np.array([0.0, 0.0, 0.0]), 120.0*np.array([1.0, 1.0, 1.0]), 0.02, None, None, 1) 
#leapct.rayTrace(g)
#leapct.display(g)

# Add noise to the data (just for demonstration purposes)
I_0 = 50000.0
g[:] = -np.log(np.random.poisson(I_0*np.exp(-g))/I_0)


# -------------------------------------------------------------------------------------------------------------------------------------- #
# --------------------------------------------------------- CPU Reconstruction --------------------------------------------------------- #
# -------------------------------------------------------------------------------------------------------------------------------------- #
# Reset the volume array to zero, otherwise iterative reconstruction algorithm will start their iterations with the true result which is cheating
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
#leapct.FBP(g,f)
#leapct.inconsistencyReconstruction(g,f)
#leapct.print_cost = True
#filters = filterSequence(1.0e0) # filter strength argument must be turned to your specific application
#filters.append(TV(leapct, delta=0.02/20.0)) # the delta argument must be turned to your specific application
#leapct.ASDPOCS(g,f,10,10,1,filters)
#leapct.SART(g,f,10,10)
#leapct.OSEM(g,f,10,10)
#leapct.LS(g,f,50,'SQS')
#leapct.RWLS(g,f,50,filters,None,'SQS')
#leapct.RDLS(g,f,50,filters,1.0,True,1)
#leapct.MLTR(g,f,10,10,filters)
#leapct.display(f)



# -------------------------------------------------------------------------------------------------------------------------------------- #
# --------------------------------------------------------- GPU Reconstruction --------------------------------------------------------- #
# -------------------------------------------------------------------------------------------------------------------------------------- #

""" device = torch.device("cuda:" + str(leapct.get_gpu()))
g = torch.from_numpy(g).to(device)
f = torch.from_numpy(f).to(device)

f[:] = 0.0

# Reconstruct the data
startTime = time.time()
#leapct.backproject(g,f)
#leapct.FBP(g,f)
#leapct.inconsistencyReconstruction(g,f)
#leapct.print_cost = True
filters = filterSequence(1.0e0)
filters.append(TV(leapct, delta=0.02/20.0))
#leapct.ASDPOCS(g,f,10,10,1,filters)
#leapct.SART(g,f,10,10)
#leapct.OSEM(g,f,10,10)
#leapct.LS(g,f,50,'SQS')
#leapct.RWLS(g,f,100,filters,None,'SQS')
leapct.RWLS(g,f,1,filters,None,'SQS')
leapct.RDLS(g,f,20,filters,1.0,True,1)
#leapct.MLTR(g,f,10,10,filters)
print('Reconstruction Elapsed Time: ' + str(time.time()-startTime))


# Post Reconstruction Smoothing (optional)

leapct.diffuse(f,0.02/20.0,4)
leapct.MedianFilter(f)
#leapct.BlurFilter(f,2.0)


# To convert a torch tensor back to a numpy array, use the following
f = f.cpu().detach().numpy()
leapct.display(f) """




# -------------------------------------------------------------------------------------------------------------------------------------- #
# ------------------------------------------------------- cropping_subchunking  -------------------------------------------------------- #
# -------------------------------------------------------------------------------------------------------------------------------------- #




whichDemo = 1
if whichDemo == 1:
    
    g=leapct.cropProjections([250, 512-1-10], None, g)
    leapct.set_default_volume()
    leapct.print_parameters()
    f = leapct.FBP(g)
    leapct.display(f)
elif whichDemo == 2:
    # In this second demo, we show how to crop the projection data down to only the rows necessary to reconstruction a subvolume.
    # This procedure is essential to processing large data sets where you don't have sufficient CPU memory to perform a certain operation.
    # Here we start with the full data projection size and crop it down, but for some applications you will run out of memory if you do
    # this, so you'll need to have the data saved to disk and then just read off the section that you need
    
    z = leapct.z_samples()
    chunkSize = leapct.get_numZ()//4
    numChunks = leapct.get_numZ()//chunkSize

    leapct_chunk = tomographicModels()

    for n in range(numChunks):
        print('*************************************************************')
        leapct_chunk.copy_parameters(leapct)
    
        sliceStart = n*chunkSize
        sliceEnd = min(z.size-1, sliceStart + chunkSize - 1)
        numZ = sliceEnd - sliceStart + 1
        if numZ <= 0:
            break

        # Set the number of z-slices for this chunk and the shift the volume to the next slab location        
        leapct_chunk.set_numZ(numZ)
        leapct_chunk.set_offsetZ(leapct_chunk.get_offsetZ() + z[sliceStart]-leapct_chunk.get_z0())
        
        # This function determines the detector row indices that you need to perform reconstruction with the
        # CT volume parameters that are currently defined.  We will use this to determine how to crop the projections
        rowRange = leapct_chunk.rowRangeNeededForBackprojection()
        
        g_chunk=leapct_chunk.cropProjections(rowRange, None, g)
        leapct_chunk.print_parameters()
        #quit()

        f_chunk = leapct_chunk.FBP(g_chunk)
        leapct_chunk.display(f_chunk)
        #'''




# -------------------------------------------------------------------------------------------------------------------------------------- #
# -------------------------------------------------------------- file I/O -------------------------------------------------------------- #
# -------------------------------------------------------------------------------------------------------------------------------------- #

""" output_dir = 'my_ct_data_folder'
parameter_dir = os.path.join(output_dir, 'parameter')
projection_dir = os.path.join(output_dir, 'projection')
recon_dir = os.path.join(output_dir, 'recon')
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
if not os.path.exists(parameter_dir):
    os.makedirs(parameter_dir)
if not os.path.exists(projection_dir):
    os.makedirs(projection_dir)
if not os.path.exists(recon_dir):
    os.makedirs(recon_dir)

# Save the parameters and data
# You can save/load data as a tif sequence, npy, or nrrd files
# To use nrrd, you'll need to install the pynrrd library like this: pip install pynrrd
leapct.save_parameters(os.path.join(output_dir, 'parameter', 'params.txt'))
leapct.save_projections(os.path.join(output_dir, 'projection', 'projections.tif'), g)
leapct.save_volume(os.path.join(output_dir, 'recon', 'recon.tif'), f)

# OK, now let's reset all parameters to demonstrate that the load_parameters function work
leapct.reset()
# Print the parameters to show that they are indeed all zeros
leapct.print_parameters()

# Now load the parameters and print them to show they loaded correctly
leapct.load_parameters(os.path.join(output_dir, 'parameter', 'params.txt'))
# Now load the data
f[:] = 0.0
g[:] = 0.0
g = leapct.load_projections(os.path.join(output_dir, 'projection', 'projections.tif'))
f = leapct.load_volume(os.path.join(output_dir, 'recon', 'recon.tif')) """
