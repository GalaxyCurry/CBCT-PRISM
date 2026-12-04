#ifndef __RESAMPLE_H
#define __RESAMPLE_H

#ifdef WIN32
#pragma once
#endif

bool downSample(float* I, int* N, float* I_dn, int* N_dn, float* factors, int whichGPU);
bool upSample(float* I, int* N, float* I_up, int* N_up, float* factors, int whichGPU);

#endif
