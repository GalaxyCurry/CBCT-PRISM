#ifndef __BACKPROJECTORS_VD_H
#define __BACKPROJECTORS_VD_H

#ifdef WIN32
#pragma once
#endif

#include "parameters.h"

/**
 * This header and associated source file provide CUDA-based voxel-driven backprojection
 * for cone-beam geometry with a flat-panel detector.
 */

bool backproject_VD(float*, float*&, parameters*, bool data_on_cpu, bool volume_on_cpu, bool accumulate = false);
bool backproject_VD(float*, float*&, parameters*, bool data_on_cpu);

#endif
