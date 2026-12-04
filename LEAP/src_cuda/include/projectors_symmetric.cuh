#ifndef __PROJECTORS_SYMMETRIC_H
#define __PROJECTORS_SYMMETRIC_H

#ifdef WIN32
#pragma once
#endif

#include "parameters.h"

/**
 * This header and associated source file provide implementions of CUDA-based forward and backprojection of
 * flat-panel cone-beam geometry where the reconstruction is assumed to be cylindrically-symmetric.
 */

bool project_symmetric(float*& g, float* f, parameters* params, bool data_on_cpu);
bool backproject_symmetric(float* g, float*& f, parameters* params, bool data_on_cpu);

bool inverse_symmetric(float* g, float*& f, parameters* params, bool data_on_cpu);


#endif
