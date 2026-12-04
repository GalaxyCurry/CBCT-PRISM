#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <algorithm>
#include <omp.h>
#include "filtered_backprojection.h"
#include "projectors.h"
#include "ray_weighting_cpu.h"
#include "projectors_symmetric_cpu.h"
#include "ramp_filter_cpu.h"
#include "cpu_utils.h"
#ifndef __USE_CPU
#include "cuda_utils.h"
#include "ramp_filter.cuh"
#include "ray_weighting.cuh"
#include "projectors_symmetric.cuh"
#endif

namespace
{
bool isConeBeamFlatPanel(const parameters* params)
{
	return params != NULL &&
		params->geometry == parameters::CONE &&
		params->detectorType == parameters::FLAT;
}

bool requireConeBeamFlatPanel(const parameters* params)
{
	if (isConeBeamFlatPanel(params))
		return true;

	printf("Error: filtered backprojection only supports cone-beam geometry with a flat-panel detector.\n");
	return false;
}
}

filteredBackprojection::filteredBackprojection()
{

}

filteredBackprojection::~filteredBackprojection()
{

}

bool filteredBackprojection::HilbertFilterProjections(float* g, parameters* params, bool data_on_cpu, float scalar, float sampleShift)
{
	return convolve1D(g, params, data_on_cpu, scalar, 1, sampleShift);
}

bool filteredBackprojection::rampFilterProjections(float* g, parameters* params, bool data_on_cpu, float scalar)
{
	return convolve1D(g, params, data_on_cpu, scalar, 0);
}

bool filteredBackprojection::convolve1D(float* g, parameters* params, bool data_on_cpu, float scalar, int whichFilter, float sampleShift)
{
	if (!requireConeBeamFlatPanel(params))
		return false;

	if (params->whichGPU < 0)
	{
		if (params->isSymmetric())
		{
			float* g_left = (float*)malloc(sizeof(float) * params->numRows * params->numCols);
			float* g_right = (float*)malloc(sizeof(float) * params->numRows * params->numCols);
			splitLeftAndRight(g, g_left, g_right, params);
			bool retVal = true;
			retVal = rampFilter1D_cpu(g_left, params, scalar);
			rampFilter1D_cpu(g_right, params, scalar);
			mergeLeftAndRight(g, g_left, g_right, params);
			free(g_left);
			free(g_right);
			return retVal;
		}
		else
		{
			if (whichFilter == 0)
				return rampFilter1D_cpu(g, params, scalar);
			else
				return Hilbert1D_cpu(g, params, scalar);
		}
	}
	else
	{
#ifndef __USE_CPU
		if (params->isSymmetric())
		{
			if (data_on_cpu)
			{
				float* g_left = (float*)malloc(sizeof(float) * params->numRows * params->numCols);
				float* g_right = (float*)malloc(sizeof(float) * params->numRows * params->numCols);
				splitLeftAndRight(g, g_left, g_right, params);
				bool retVal = rampFilter1D(g_left, params, data_on_cpu, scalar);
				rampFilter1D(g_right, params, data_on_cpu, scalar);
				mergeLeftAndRight(g, g_left, g_right, params);
				free(g_left);
				free(g_right);
				return retVal;
			}
			else
				return rampFilter1D_symmetric(g, params, scalar);
		}
		else
		{
			if (whichFilter == 0)
			{
				/*
				ray_derivative(g, params, data_on_cpu, scalar, 1.0);
				return Hilbert1D(g, params, data_on_cpu, 1.0, -1.0);
				//*/
				return rampFilter1D(g, params, data_on_cpu, scalar);
			}
			else
				return Hilbert1D(g, params, data_on_cpu, scalar, sampleShift);
		}
#else
		return false;
#endif
	}
}

bool filteredBackprojection::preRampFiltering(float* g, parameters* params, bool data_on_cpu)
{
	if (!requireConeBeamFlatPanel(params))
		return false;

	if (params->muSpecified())
	{
		printf("Error: does not apply to ART!\n");
		return false;
	}

	if (params->whichGPU < 0 || data_on_cpu == false)
	{
		// no transfers to/from GPU are necessary; just run the code
		if (params->helicalPitch != 0.0)
			return true;
		else
		{
#ifndef __USE_CPU
			applyPreRampFilterWeights(g, params, data_on_cpu);
			return true;
#else
			return applyPreRampFilterWeights_CPU(g, params);
#endif
		}
	}
	else
	{
#ifndef __USE_CPU
		if (getAvailableGPUmemory(params->whichGPU) < params->projectionDataSize())
		{
			printf("Error: insufficient GPU memory\n");
			return false;
		}

		bool retVal = true;

		cudaSetDevice(params->whichGPU);
		//cudaError_t cudaStatus;

		float* dev_g = copyProjectionDataToGPU(g, params, params->whichGPU);
		if (dev_g == 0)
		{
			printf("Error: failed to copy projections to gpu!\n");
			return false;
		}
		retVal = preRampFiltering(dev_g, params, false);

		pullProjectionDataFromGPU(g, params, dev_g, params->whichGPU);

		if (dev_g != 0)
			cudaFree(dev_g);
		return retVal;
#else
		return false;
#endif
	}
}

bool filteredBackprojection::postRampFiltering(float* g, parameters* params, bool data_on_cpu)
{
	if (!requireConeBeamFlatPanel(params))
		return false;

	if (params->muSpecified())
	{
		printf("Error: does not apply to ART!\n");
		return false;
	}

	if (params->whichGPU < 0 || data_on_cpu == false)
	{
		// no transfers to/from GPU are necessary; just run the code
		if (params->helicalPitch != 0.0)
			return applyPostRampFilterWeights(g, params, false);
		else
		{
			#ifndef __USE_CPU
				return applyPostRampFilterWeights(g, params, data_on_cpu);
			#else
				return applyPostRampFilterWeights_CPU(g, params);
			#endif
		}
	}
	else
	{
		#ifndef __USE_CPU
		if (getAvailableGPUmemory(params->whichGPU) < params->projectionDataSize())
		{
			printf("Error: insufficient GPU memory\n");
			return false;
		}

		bool retVal = true;

		cudaSetDevice(params->whichGPU);
		//cudaError_t cudaStatus;

		float* dev_g = copyProjectionDataToGPU(g, params, params->whichGPU);
		if (dev_g == 0)
		{
			printf("Error: failed to copy projections to gpu!\n");
			return false;
		}
		retVal = postRampFiltering(dev_g, params, false);

		pullProjectionDataFromGPU(g, params, dev_g, params->whichGPU);

		if (dev_g != 0)
			cudaFree(dev_g);
		return retVal;
		#else
		return false;
		#endif
	}
}

bool filteredBackprojection::filterProjections(float* g, float* g_out, parameters* params, bool data_on_cpu)
{
	if (!requireConeBeamFlatPanel(params))
		return false;

	if (params->muSpecified())
	{
		printf("Error: attenuated x-ray transform FBP is not supported by cone-beam filtered backprojection.\n");
		return false;
	}

	int extraCols = 0;

	if (params->offsetScan)
	{
		extraCols = zeroPadForOffsetScan_numberOfColsToAdd(params);
		if (g_out == NULL || g_out == g)
		{
			printf("Error: to perform offsetScan filtering, one must provide a place to store the output because the size of the data changes\n");
			return false;
		}
	}

	if (params->whichGPU < 0 || data_on_cpu == false)
	{
		if (params->offsetScan && extraCols > 0)
		{
			if (params->whichGPU >= 0 && data_on_cpu == false)
			{
				//printf("Error: currently offsetScan reconstruction only works for input data that resides on the CPU (but calculations can be done on CPU or GPU)\n");
				//printf("Please submit a new feature request\n");
				//return false;
				g = zeroPadForOffsetScan_GPU(g, params, g_out);
			}
			else
			{
				if (zeroPadForOffsetScan(g, params, g_out) == NULL)
				{
					// no padding was needed, so just copy g into g_out
					equal_cpu(g_out, g, params->numAngles, params->numRows, params->numCols);
				}
				else
					g = g_out;
			}
			params->offsetScan = false;
		}

		// no transfers to/from GPU are necessary; just run the code
		if (params->helicalPitch != 0.0)
		{
			#ifndef __USE_CPU
			parallelRay_derivative(g, params, false);
			applyPostRampFilterWeights(g, params, false);
			if (params->inconsistencyReconstruction == true && params->offsetScan_has_adequate_angular_range() == true)
				return true;
			else
				return HilbertFilterProjections(g, params, false, FBPscalar(params), -1.0);
			#else
			printf("Error: helical FBP filtering is only implemented on the GPU at this time!\n");
			return false;
			#endif
		}
		else
		{
			#ifndef __USE_CPU
			applyPreRampFilterWeights(g, params, data_on_cpu);
			if (params->muCoeff != 0.0)
				convertARTtoERT(g, params, data_on_cpu, false);
			if (params->lambdaTomography)
			{
				if (params->whichGPU < 0)
					Laplacian_cpu(g, 1, false, params, -1.0);
				else
					Laplacian_gpu(g, 1, false, params, data_on_cpu, -1.0);
			}
			else if (params->inconsistencyReconstruction == true && params->offsetScan_has_adequate_angular_range() == true)
			{
				if (params->whichGPU < 0)
					ray_derivative_cpu(g, params);
				else
					ray_derivative(g, params, data_on_cpu);
			}
			else
				rampFilterProjections(g, params, data_on_cpu, FBPscalar(params));
			if (params->muCoeff != 0.0)
				convertARTtoERT(g, params, data_on_cpu, true);
			return applyPostRampFilterWeights(g, params, data_on_cpu);
			#else
			applyPreRampFilterWeights_CPU(g, params);
			if (params->muCoeff != 0.0)
				convertARTtoERT_CPU(g, params, false);
			if (params->lambdaTomography == true)
			{
				Laplacian_cpu(g, 1, false, params, -1.0);
			}
			else if (params->inconsistencyReconstruction == true && params->offsetScan_has_adequate_angular_range() == true)
			{
				ray_derivative_cpu(g, params);
			}
			else
				rampFilterProjections(g, params, data_on_cpu, FBPscalar(params));
			if (params->muCoeff != 0.0)
				convertARTtoERT_CPU(g, params, true);
			return applyPostRampFilterWeights_CPU(g, params);
			#endif
		}
	}
	else
	{
		#ifndef __USE_CPU
		if (getAvailableGPUmemory(params->whichGPU) < params->projectionDataSize())
		{
			printf("Error: insufficient GPU memory\n");
			return false;
		}

		bool retVal = true;

		cudaSetDevice(params->whichGPU);
		//cudaError_t cudaStatus;

		float* dev_g = 0;

		//*
		if (params->offsetScan == true && extraCols > 0)
		{
			float* g_pad = NULL;
			if (g_out != NULL && g_out != g)
				g_pad = zeroPadForOffsetScan(g, params, g_out);
			else
				g_pad = zeroPadForOffsetScan(g, params);
			if (g_pad != NULL)
			{
				dev_g = copyProjectionDataToGPU(g_pad, params, params->whichGPU);
				params->offsetScan = false;
				if (g_out == NULL || g_out == g)
					free(g_pad);
			}
			else
			{
				printf("Error in filterProjections: zeroPadForOffsetScan failed!\n");
				return false;
			}
		}
		else
		{
			dev_g = copyProjectionDataToGPU(g, params, params->whichGPU);
		}
		//*/

		//dev_g = copyProjectionDataToGPU(g, params, params->whichGPU);
		if (dev_g == 0)
		{
			printf("Error: failed to copy projections to gpu!\n");
			return false;
		}
		retVal = filterProjections(dev_g, dev_g, params, false);

		if (g_out == NULL)
			pullProjectionDataFromGPU(g, params, dev_g, params->whichGPU);
		else
			pullProjectionDataFromGPU(g_out, params, dev_g, params->whichGPU);

		if (dev_g != 0)
			cudaFree(dev_g);
		return retVal;
		#else
		return false;
		#endif
	}
}

bool filteredBackprojection::execute(float* g, float* f, parameters* params, bool data_on_cpu)
{
	return execute(g, f, params, data_on_cpu, data_on_cpu);
}

bool filteredBackprojection::execute(float* g, float* f, parameters* params, bool data_on_cpu, bool volume_on_cpu, bool accumulate)
{
	if (!requireConeBeamFlatPanel(params))
		return false;

	if (params->helicalPitch != 0.0 && params->whichGPU < 0)
	{
		printf("Error: CPU-based FBP not yet implemented for helical cone-beam geometry\n");
		return false;
	}

	if (params->muSpecified())
	{
		printf("Error: attenuated x-ray transform FBP is not supported by cone-beam filtered backprojection.\n");
		return false;
	}

	if (params->whichGPU < 0 || data_on_cpu == false)
	{
		float* g_pad = NULL;
		float* g_save = g;
		if (params->offsetScan)
		{
			if (params->whichGPU >= 0 && data_on_cpu == false)
			{
				//printf("Error: currently offsetScan reconstruction only works for input data that resides on the CPU (but calculations can be done on CPU or GPU)\n");
				//printf("Please submit a new feature request\n");
				//return false;
				g_pad = zeroPadForOffsetScan_GPU(g, params);
			}
			else
			{
				g_pad = zeroPadForOffsetScan(g, params);
			}
			if (g_pad != NULL)
				g = g_pad;
			params->offsetScan = false;
		}

		// no transfers to/from GPU are necessary; just run the code
		//printf("WARNING: disabling filtering in FBP for debugging purposes!!!!\n");
		//printf("sum = %f\n", sum(g, make_int3(params->numAngles, params->numRows, params->numCols), params->whichGPU));
		filterProjections(g, NULL, params, false);
		//printf("sum = %f\n", sum(g, make_int3(params->numAngles, params->numRows, params->numCols), params->whichGPU));

		bool retVal = true;
		bool doWeightedBackprojection_save = params->doWeightedBackprojection;
		params->doWeightedBackprojection = true;
		bool doExtrapolation_save = params->doExtrapolation;
		if (params->helicalPitch == 0.0)
			params->doExtrapolation = true;
		if (params->isSymmetric())
		{
#ifndef __USE_CPU
			if (params->whichGPU < 0)
				retVal = CPUinverse_symmetric(g, f, params);
			else
				retVal = inverse_symmetric(g, f, params, data_on_cpu);
#else
			retVal = CPUinverse_symmetric(g, f, params);
#endif
		}
		else
			retVal = proj.backproject(g, f, params, data_on_cpu, volume_on_cpu, accumulate);
		params->doWeightedBackprojection = doWeightedBackprojection_save;
		params->doExtrapolation = doExtrapolation_save;
		params->colShiftFromFilter = 0.0;
		params->rowShiftFromFilter = 0.0;

		if (g_pad != NULL)
		{
			if (data_on_cpu)
				free(g_pad);
			else
				cudaFree(g_pad);
		}

		return retVal;
	}
	else
	{
#ifndef __USE_CPU

		// params->whichGPU >= 0 && data_on_cpu == true
		int numVolumeData = 1;
		if (volume_on_cpu == false)
			numVolumeData = 0;
		int numProjectionData = 1;
		//if (data_on_cpu == false)
		//	numProjectionData = 0;

		if (params->hasSufficientGPUmemory(false, 0, numProjectionData, numVolumeData) == false)
		{
			printf("Error: insufficient GPU memory\n");
			return false;
		}

		bool retVal = true;

		cudaSetDevice(params->whichGPU);
		cudaError_t cudaStatus;
		float* dev_g = 0;

		/*
		float* g_pad = zeroPadForOffsetScan(g, params);
		if (g_pad != NULL)
		{
			dev_g = copyProjectionDataToGPU(g_pad, params, params->whichGPU);
			params->offsetScan = false;
			free(g_pad);
		}
		else
		{
			dev_g = copyProjectionDataToGPU(g, params, params->whichGPU);
		}
		//*/

		//*
		dev_g = zeroPadForOffsetScan_GPU(g, params, NULL, true);
		if (dev_g == NULL)
			dev_g = copyProjectionDataToGPU(g, params, params->whichGPU);
		params->offsetScan = false;
		//*/

		if (dev_g == 0)
			return false;

		float* dev_f = 0;
		if (volume_on_cpu)
		{
			if ((cudaStatus = cudaMalloc((void**)&dev_f, uint64(params->numX) * uint64(params->numY) * uint64(params->numZ) * sizeof(float))) != cudaSuccess)
			{
				fprintf(stderr, "cudaMalloc(volume) failed!\n");
				if (dev_g != 0)
					cudaFree(dev_g);
				return false;
			}
		}
		else
			dev_f = f;

		retVal = execute(dev_g, dev_f, params, false, false, accumulate);

		if (volume_on_cpu)
		{
			pullVolumeDataFromGPU(f, params, dev_f, params->whichGPU);
			if (dev_f != 0)
				cudaFree(dev_f);
		}
		if (dev_g != 0)
			cudaFree(dev_g);
		return retVal;
#else
		return false;
#endif
	}
}
