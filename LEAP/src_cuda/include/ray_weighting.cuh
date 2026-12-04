#ifndef __RAY_WEIGHTING_CUH
#define __RAY_WEIGHTING_CUH

#ifdef WIN32
#pragma once
#endif

#include "parameters.h"
#include <stdlib.h>

/**
 * This header and associated source file provide CUDA-based implementations of functions to calculate
 * the ray weighting steps of various FBP algorithms.
 */


bool applyPreRampFilterWeights_GPU(float* g, parameters*, bool data_on_cpu);
bool applyPostRampFilterWeights_GPU(float* g, parameters*, bool data_on_cpu);

bool convertARTtoERT(float* g, parameters*, bool data_on_cpu, bool doInverse=false);

bool applyViewDependentPolarWeights_gpu(float* g, parameters* params, float* w, bool data_on_cpu, bool doInverse);

#endif
