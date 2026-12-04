#ifndef __PROJECTORS_EXTENDEDSF_H
#define __PROJECTORS_EXTENDEDSF_H

#ifdef WIN32
#pragma once
#endif

#include "parameters.h"

/**
 * This header and associated source file provide implementions of CUDA-based (modified) Separable Footprint forward and backprojection of
 * flat-panel cone-beam geometry where the voxel sizes are significantly larger or smaller than the default values.
 */

bool project_eSF(float*&, float*, parameters*, bool data_on_cpu, bool volume_on_cpu, bool accumulate = false);
bool backproject_eSF(float*, float*&, parameters*, bool data_on_cpu, bool volume_on_cpu, bool accumulate = false);

bool project_eSF(float*&, float*, parameters*, bool data_on_cpu);
bool backproject_eSF(float*, float*&, parameters*, bool data_on_cpu);


#endif
