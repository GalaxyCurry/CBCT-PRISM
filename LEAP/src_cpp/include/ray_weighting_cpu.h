#ifndef __RAY_WEIGHTING_CPU_H
#define __RAY_WEIGHTING_CPU_H

#ifdef WIN32
#pragma once
#endif

#include "parameters.h"
#include <stdlib.h>

/**
 * This header and associated source file provide CPU-based implementations (accelerated by OpenMP) of functions to calculate
 * the ray weighting steps for flat-panel cone-beam FBP.
 */

bool applyPreRampFilterWeights(float* g, parameters*, bool data_on_cpu);
bool applyPostRampFilterWeights(float* g, parameters*, bool data_on_cpu);

float FBPscalar(parameters*);
float* setViewWeights(parameters*);
float* setParkerWeights(parameters*);
float* setRedundantAndNonEquispacedViewWeights(parameters*, float* w = NULL);
float* setInverseConeWeight(parameters*);
float* setPreRampFilterWeights(parameters*);

float* setOffsetScanWeights(parameters*);

bool applyPreRampFilterWeights_CPU(float* g, parameters*);
bool applyPostRampFilterWeights_CPU(float* g, parameters*);

bool convertARTtoERT_CPU(float* g, parameters*, bool doInverse = false);

float* setViewDependentPolarWeights(parameters*);

#endif
