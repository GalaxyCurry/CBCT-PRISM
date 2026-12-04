#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <algorithm>
#include <omp.h>
#include "projectors.h"
#include "projectors_SF_cpu.h"
#include "cuda_utils.h"
#include "projectors_symmetric_cpu.h"
#ifndef __USE_CPU
#include "projectors_SF.cuh"
#include "projectors_symmetric.cuh"
#include "projectors_attenuated.cuh"
#include "backprojectors_VD.cuh"
#endif

projectors::projectors()
{

}

projectors::~projectors()
{

}

bool projectors::project(float* g, float* f, parameters* params, bool data_on_cpu)
{
	return project(g, f, params, data_on_cpu, data_on_cpu);
}

bool projectors::project(float* g, float* f, parameters* params, bool data_on_cpu, bool volume_on_cpu, bool accumulate)
{
	if (params == NULL)
		return false;
	if (params->allDefined() == false || g == NULL || f == NULL)
	{
		printf("ERROR: project: invalid parameters or invalid input arrays!\n");
		return false;
	}
	if (params->geometry != parameters::CONE || params->detectorType != parameters::FLAT)
	{
		printf("Error: projectors only supports cone-beam geometry with a flat-panel detector.\n");
		return false;
	}
#ifndef __USE_CPU
	else if (params->whichGPU >= 0)
	{
		int numVolumeData = 1;
		if (volume_on_cpu == false)
			numVolumeData = 0;
		int numProjectionData = 1;
		if (data_on_cpu == false)
			numProjectionData = 0;

		if (data_on_cpu)
		{
			if (params->hasSufficientGPUmemory(false, 0, numProjectionData, numVolumeData) == false)
			{
				printf("Error: insufficient GPU memory\n");
				return false;
			}
		}

		if (params->isSymmetric())
			return project_symmetric(g, f, params, data_on_cpu);
		else if (params->muSpecified())
			return project_attenuated(g, f, params, data_on_cpu);
		else
			return project_SF(g, f, params, data_on_cpu, volume_on_cpu, accumulate);
	}
#endif
	else
	{
		if (params->isSymmetric())
			return CPUproject_symmetric(g, f, params);

		if (params->useSF())
		{
			return CPUproject_SF_cone(g, f, params);
		}
		else
		{
			printf("Error: CPU-based cone-beam projector requires voxel dimensions near the nominal size.\n");
			printf("Please change the voxel dimensions or use the GPU-based projector.\n");
			return false;
		}
	}
}

bool projectors::backproject(float* g, float* f, parameters* params, bool data_on_cpu)
{
	return backproject(g, f, params, data_on_cpu, data_on_cpu);
}

bool projectors::backproject(float* g, float* f, parameters* params, bool data_on_cpu, bool volume_on_cpu, bool accumulate)
{
	if (params == NULL || params->allDefined() == false || g == NULL || f == NULL)
	{
		printf("ERROR: backproject: invalid parameters or invalid input arrays!\n");
		return false;
	}
	if (params->geometry != parameters::CONE || params->detectorType != parameters::FLAT)
	{
		printf("Error: projectors only supports cone-beam geometry with a flat-panel detector.\n");
		return false;
	}
#ifndef __USE_CPU
	else if (params->whichGPU >= 0)
	{
		int numVolumeData = 1;
		if (volume_on_cpu == false)
			numVolumeData = 0;
		int numProjectionData = 1;
		if (data_on_cpu == false)
			numProjectionData = 0;

		if (data_on_cpu)
		{
			if (params->hasSufficientGPUmemory(false, 0, numProjectionData, numVolumeData) == false)
			{
				printf("Error: insufficient GPU memory\n");
				printf("available memory: %f\n", getAvailableGPUmemory(params->whichGPU));
				printf("required memory: %f\n", params->requiredGPUmemory(0, numProjectionData, numVolumeData));

				return false;
			}
		}

		if (params->isSymmetric())
			return backproject_symmetric(g, f, params, data_on_cpu);
		else if (params->muSpecified())
			return backproject_attenuated(g, f, params, data_on_cpu);
		else if (params->whichProjector == parameters::VOXEL_DRIVEN /* && (params->helicalPitch == 0.0 || params->doWeightedBackprojection == false)*/)
			return backproject_VD(g, f, params, data_on_cpu, volume_on_cpu, accumulate);
		else
			return backproject_SF(g, f, params, data_on_cpu, volume_on_cpu, accumulate);
	}
#endif
	else
	{
		if (params->mu != NULL)
		{
			printf("Error: attenuated radon transform for voxelize attenuation map only works for GPU projectors!\n");
			return false;
		}

		if (params->isSymmetric())
			return CPUbackproject_symmetric(g, f, params);

		if (params->useSF())
		{
			return CPUbackproject_SF_cone(g, f, params);
		}
		else
		{
			printf("Error: CPU-based cone-beam backprojector requires voxel dimensions near the nominal size.\n");
			printf("Please change the voxel dimensions or use the GPU-based backprojector.\n");
			return false;
		}
	}
}

bool projectors::weightedBackproject(float* g, float* f, parameters* params, bool data_on_cpu)
{
	return weightedBackproject(g, f, params, data_on_cpu, data_on_cpu);
}

bool projectors::weightedBackproject(float* g, float* f, parameters* params, bool data_on_cpu, bool volume_on_cpu, bool accumulate)
{
	if (params == NULL)
	{
		printf("ERROR: weightedBackproject: invalid parameters!\n");
		return false;
	}

	bool doWeightedBackprojection_save = params->doWeightedBackprojection;
	params->doWeightedBackprojection = true;
	bool doExtrapolation_save = params->doExtrapolation;
	params->doExtrapolation = true;
	bool retVal = backproject(g, f, params, data_on_cpu, volume_on_cpu, accumulate);
	params->doWeightedBackprojection = doWeightedBackprojection_save;
	params->doExtrapolation = doExtrapolation_save;
	return retVal;
}
