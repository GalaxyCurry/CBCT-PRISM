#ifndef __PROJECTORS_SIDDON_CUH
#define __PROJECTORS_SIDDON_CUH

#ifdef WIN32
#pragma once
#endif

#include "parameters.h"

bool project_Siddon(float*&, float*, parameters*, bool data_on_cpu);
bool backproject_Siddon(float*, float*&, parameters*, bool data_on_cpu);

bool project_cone(float*&, float*, parameters*, bool data_on_cpu);
bool backproject_cone(float*, float*&, parameters*, bool data_on_cpu);

#endif
