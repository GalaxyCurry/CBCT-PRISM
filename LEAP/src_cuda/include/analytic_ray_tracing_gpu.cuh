#ifndef __ANALYTIC_RAY_TRACING_CUH
#define __ANALYTIC_RAY_TRACING_CUH

#ifdef WIN32
#pragma once
#endif

#include <stdlib.h>
#include <vector>
#include "parameters.h"
#include "phantom.h"

/**
 * Provides GPU analytic ray tracing through geometric solids for cone-beam
 * geometry with a flat-panel detector.
 */

struct geometricSolid
{
	int type;
    float3 centers;
    float3 radii;
    float val;
    float A[9];
    float clippingPlanes[6][4];
    
    bool isRotated;
    int numClippingPlanes;
    float2 clipCone;
};

// Configure GPU ray tracing parameters. The caller must provide cone-beam,
// flat-panel geometry.
void setConstantMemoryGeometryParameters(parameters* params, int oversampling = 1);

// Returns false for geometries other than cone-beam with a flat-panel detector.
bool rayTrace_gpu(float* g, parameters* params, phantom* aPhantom, bool data_on_cpu, int oversampling = 1);

#endif
