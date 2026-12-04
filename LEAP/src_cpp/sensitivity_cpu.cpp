#include "sensitivity_cpu.h"
#include <omp.h>
#include <math.h>

bool sensitivity_CPU(float*& s, parameters* params)
{
    if (s == NULL || params == NULL || params->geometry != parameters::CONE ||
        params->detectorType != parameters::FLAT)
        return false;
    return sensitivity_cone_CPU(s, params);
}

bool sensitivity_cone_CPU(float*& s, parameters* params)
{
    if (s == NULL || params == NULL || params->geometry != parameters::CONE ||
        params->detectorType != parameters::FLAT)
        return false;

    bool normalizeConeAndFanCoordinateFunctions_save = params->normalizeConeAndFanCoordinateFunctions;
    params->normalizeConeAndFanCoordinateFunctions = true;
    float u_min = params->u(0);
    float u_max = params->u(params->numCols-1);

    float v_min = params->v(0);
    float v_max = params->v(params->numRows - 1);
    params->normalizeConeAndFanCoordinateFunctions = normalizeConeAndFanCoordinateFunctions_save;

    float magFactor = params->sod / params->sdd;
    float scalar = (params->voxelWidth * params->voxelWidth / (magFactor*params->pixelWidth)) * (params->voxelHeight / (magFactor*params->pixelHeight)) * params->sod * params->sod;

    if (params->volumeDimensionOrder == parameters::ZYX)
    {
        omp_set_num_threads(omp_get_num_procs());
        #pragma omp parallel for schedule(dynamic)
        for (int iz = 0; iz < params->numZ; iz++)
        {
            float z = iz * params->voxelHeight + params->z_0();
            float* zSlice = &s[uint64(iz)* uint64(params->numY*params->numX)];
            for (int iy = 0; iy < params->numY; iy++)
            {
                float y = iy * params->voxelWidth + params->y_0();
                float* xLine = &zSlice[iy*params->numX];
                for (int ix = 0; ix < params->numX; ix++)
                {
                    float x = ix * params->voxelWidth + params->x_0();
                    double curVal = 0.0;
                    for (int iphi = 0; iphi < params->numAngles; iphi++)
                    {
                        float cos_phi = cos(params->phis[iphi]);
                        float sin_phi = sin(params->phis[iphi]);
                        float z_source = params->z_source(iphi);

                        float v_denom_inv = 1.0 / (params->sod - x * cos_phi - y * sin_phi);
                        float u_arg = (-sin_phi * x + cos_phi * y + params->tau) * v_denom_inv;
                        float v_arg = (z - z_source) * v_denom_inv;
                        if (params->helicalPitch == 0.0)
                        {
                            if (u_min <= u_arg && u_arg <= u_max /*&& v_min <= v_arg && v_arg <= v_max*/)
                                curVal += scalar * sqrt(1.0 + u_arg * u_arg + v_arg * v_arg) * v_denom_inv * v_denom_inv;
                        }
                        else
                        {
                            if (u_min <= u_arg && u_arg <= u_max && v_min <= v_arg && v_arg <= v_max)
                                curVal += scalar * sqrt(1.0 + u_arg * u_arg + v_arg * v_arg) * v_denom_inv * v_denom_inv;
                        }
                    }
                    if (curVal == 0.0)
                        curVal = 1.0;
                    xLine[ix] = float(curVal);
                }
            }
        }
    }
    else
    {
        omp_set_num_threads(omp_get_num_procs());
        #pragma omp parallel for schedule(dynamic)
        for (int ix = 0; ix < params->numX; ix++)
        {
            float* xSlice = &s[uint64(ix) * uint64(params->numY * params->numZ)];
            float x = ix*params->voxelWidth + params->x_0();
            for (int iy = 0; iy < params->numY; iy++)
            {
                float* zLine = &xSlice[iy * params->numZ];
                float y = iy * params->voxelWidth + params->y_0();
                for (int iz = 0; iz < params->numZ; iz++)
                {
                    float z = iz * params->voxelHeight + params->z_0();
                    double curVal = 0.0;
                    for (int iphi = 0; iphi < params->numAngles; iphi++)
                    {
                        float cos_phi = cos(params->phis[iphi]);
                        float sin_phi = sin(params->phis[iphi]);
                        float z_source = params->z_source(iphi);

                        float v_denom_inv = 1.0 / (params->sod - x * cos_phi - y * sin_phi);
                        float u_arg = (-sin_phi * x + cos_phi * y + params->tau) * v_denom_inv;
                        float v_arg = (z - z_source) * v_denom_inv;
                        if (params->helicalPitch == 0.0)
                        {
                            if (u_min <= u_arg && u_arg <= u_max /*&& v_min <= v_arg && v_arg <= v_max*/)
                                curVal += scalar * sqrt(1.0 + u_arg * u_arg + v_arg * v_arg) * v_denom_inv * v_denom_inv;
                        }
                        else
                        {
                            if (u_min <= u_arg && u_arg <= u_max && v_min <= v_arg && v_max <= v_arg)
                                curVal += scalar * sqrt(1.0 + u_arg * u_arg + v_arg * v_arg) * v_denom_inv * v_denom_inv;
                        }
                    }
                    if (curVal == 0.0)
                        curVal = 1.0;
                    zLine[iz] = float(curVal);
                }
            }
        }
    }
    return true;
}
