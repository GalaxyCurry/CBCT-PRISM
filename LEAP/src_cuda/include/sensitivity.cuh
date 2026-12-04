#ifndef __SENSITIVITY_H
#define __SENSITIVITY_H

#ifdef WIN32
#pragma once
#endif

#include "parameters.h"

/**
 * Provides a CUDA implementation of volumetric sensitivity (the backprojection
 * of projection data filled with ones) for cone-beam geometry with a flat-panel
 * detector. This is used by SART, MLEM, and OSEM algorithms.
 */

// Returns false for geometries other than cone-beam with a flat-panel detector.
bool sensitivity_gpu(float*& f, parameters* params, bool data_on_cpu);

#endif
