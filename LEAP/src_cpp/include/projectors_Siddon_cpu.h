#ifndef __PROJECTORS_SIDDON_CPU_H
#define __PROJECTORS_SIDDON_CPU_H

#ifdef WIN32
#pragma once
#endif

#include "parameters.h"

bool CPUproject_cone(float*, float*, parameters*);
bool CPUbackproject_cone(float*, float*, parameters*);

float projectLine(float* f, parameters* params, float* pos, float* traj);

#endif
