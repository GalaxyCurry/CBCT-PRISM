#ifndef __PROJECTORS_SF_H
#define __PROJECTORS_SF_H

#ifdef WIN32
#pragma once
#endif

#include "parameters.h"

/**
 * This header and associated source file provide implementions of CUDA-based (modified) Separable Footprint forward and backprojection of
 * flat-panel cone-beam geometry where the voxel sizes are close to the default values.
 */

bool project_SF(float*&, float*, parameters*, bool data_on_cpu, bool volume_on_cpu, bool accumulate = false);
bool backproject_SF(float*, float*&, parameters*, bool data_on_cpu, bool volume_on_cpu, bool accumulate = false);

bool project_SF(float*&, float*, parameters*, bool data_on_cpu);
bool backproject_SF(float*, float*&, parameters*, bool data_on_cpu);


#endif
