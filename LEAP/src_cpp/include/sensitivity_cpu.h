#ifndef __SENSITIVITY_CPU_H
#define __SENSITIVITY_CPU_H

#ifdef WIN32
#pragma once
#endif

#include "parameters.h"

/**
 * This header and associated source file provide CPU-based implementations (accelerated by OpenMP) of functions to calculate
 * the volumetric sensitivity of cone-beam flat-panel CT geometry. In other words, it calculates the backprojection of data where all
 * of the elements are equal to one.  Such a calculation are required for SART, MLEM, and OSEM algorithms.
 * One could simply just use the backproject command, but knowning that all projection data elements are equal to one enables
 * faster calculation.
 */

bool sensitivity_CPU(float*&, parameters*);
bool sensitivity_cone_CPU(float*&, parameters*);

#endif
