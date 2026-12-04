////////////////////////////////////////////////////////////////////////////////
// Copyright 2023-2024 Kyle Champley
// LEAP project developers. See the LICENSE file for details.
// SPDX-License-Identifier: MIT
//
// LivermorE AI Projector for Computed Tomography (LEAP)
// cuda module for the voxel-driven backprojection
////////////////////////////////////////////////////////////////////////////////

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <algorithm>
#include "log.h"
#include "cuda_runtime.h"
//#include "device_launch_parameters.h"
#include "backprojectors_VD.cuh"
#include "cuda_utils.h"
//#include "ray_weighting_cpu.h"
//#include "ray_weighting.cuh"

//#define NUM_SLICES_PER_THREAD 1
#define NUM_SLICES_PER_THREAD 8

__constant__ float d_q_helical;
__constant__ float d_v_min_inv;
__constant__ float d_v_max_inv;
__constant__ float d_weightFcnTransition;
__constant__ float d_weightFcnParameter;
__constant__ float d_phi_start;
__constant__ float d_phi_end;

__device__ float helicalConeWeight_vox(float v)
{
    const float abs_v_hat = (v >= 0.0f) ? v * d_v_max_inv : v * d_v_min_inv;

    if (abs_v_hat <= d_q_helical)
        return 1.0f;
    else if (abs_v_hat > 1.0f)
        return 0.0f;
    else if (abs_v_hat <= d_weightFcnTransition)
        return d_weightFcnParameter * (abs_v_hat - d_q_helical) * (abs_v_hat - d_q_helical) + 1.0f;
    else
        return -1.0f * d_weightFcnParameter * (abs_v_hat - 1.0f) * (abs_v_hat - 1.0f);
}

//#####################################################################################################################
//#####################################################################################################################




__global__ void coneBeamWeightedHelicalBackprojectorKernel_vox(cudaTextureObject_t g, const int4 N_g, const float4 T_g, const float4 startVals_g, float* f, const int4 N_f, const float4 T_f, const float4 startVals_f, const float R, const float D, const float tau, const float rFOVsq, const float* phis, const int volumeDimensionOrder, bool accum)
{
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = threadIdx.z + blockIdx.z * blockDim.z;
    if (i >= N_f.x || j >= N_f.y || k >= N_f.z)
        return;

    uint64 ind;
    if (volumeDimensionOrder == 0)
        ind = uint64(i) * uint64(N_f.y * N_f.z) + uint64(j * N_f.z + k);
    else
        ind = uint64(k) * uint64(N_f.y * N_f.x) + uint64(j * N_f.x + i);

    const float x = i * T_f.x + startVals_f.x;
    const float y = j * T_f.y + startVals_f.y;
    const float z = k * T_f.z + startVals_f.z;
    if (x * x + y * y > rFOVsq)
    {
        f[ind] = 0.0f;
        return;
    }

    const float Tv_inv = 1.0f / T_g.y;
    const float Tu_inv = 1.0f / T_g.z;

    const float v_min = 1.0f / d_v_min_inv;
    const float v_max = 1.0f / d_v_max_inv;
    const float atan_term = atan(2.0f * tau * R / (R * R - tau * tau));
    const float twoPI_inv = 1.0f / (2.0f * PI);
    const float neg_twoPI_pitch = -2.0f * PI * T_g.w;
    const float neg_twoPI_pitch_inv = 1.0f / neg_twoPI_pitch;

    float val = 0.0f;
    for (int l = 0; l < N_g.x; l++)
    {
        const float phi_cur = phis[l];
        //const float z_source_over_T_v = (phi * T_g.w + startVals_g.w) * Tv_inv;
        const float z_source = (phi_cur * T_g.w + startVals_g.w);
        const float sin_phi = sin(phi_cur);
        const float cos_phi = cos(phi_cur);

        const float R_minus_x_dot_theta = R - x * cos_phi - y * sin_phi;
        const float R_minus_x_dot_theta_inv = 1.0f / R_minus_x_dot_theta;

        const float v_val = (z - z_source) * R_minus_x_dot_theta_inv;
        const float centralWeight = helicalConeWeight_vox(v_val);
        if (centralWeight > 0.0f)
        {
            const float L = (float)l + 0.5f;
            const float u_val = (cos_phi * y - sin_phi * x + tau) * R_minus_x_dot_theta_inv;
            const float u_arg = (u_val - startVals_g.z) * Tu_inv + 0.5f;
            const float v_arg = (v_val - startVals_g.y) * Tv_inv + 0.5f;

            //const float backprojectionWeight = sqrtf(1.0f + u_val * u_val) * R_minus_x_dot_theta_inv * R_minus_x_dot_theta_inv;
            const float backprojectionWeight = sqrtf(1.0f + u_val * u_val + v_val * v_val) * R_minus_x_dot_theta_inv;

            // Calculate the View Redundancy Weight
            const float phi_cur_conj = phi_cur - 2.0f * atan(u_val) + atan_term + PI;
            const float R_minus_x_dot_theta_conj = R - x * cos(phi_cur_conj) - y * sin(phi_cur_conj);
            const float R_minus_x_dot_theta_inv_conj = 1.0f / R_minus_x_dot_theta_conj;
            float sumWeights = 0.0f;

            const float v_val_shift = neg_twoPI_pitch * R_minus_x_dot_theta_inv;

            const float v_bound_A = (v_val_shift > 0.0f) ? (v_min - v_val) * R_minus_x_dot_theta * neg_twoPI_pitch_inv : (v_max - v_val) * R_minus_x_dot_theta * neg_twoPI_pitch_inv;
            const float v_bound_B = (v_val_shift < 0.0f) ? (v_min - v_val) * R_minus_x_dot_theta * neg_twoPI_pitch_inv : (v_max - v_val) * R_minus_x_dot_theta * neg_twoPI_pitch_inv;

            const int N_turns_below = max(int(ceil((d_phi_start - phi_cur) * twoPI_inv)), int(ceil(v_bound_A)));
            const int N_turns_above = min(int(floor((d_phi_end - phi_cur) * twoPI_inv)), int(floor(v_bound_B)));
            for (int iturn = N_turns_below; iturn <= N_turns_above; iturn++)
            {
                if (iturn != 0)
                    sumWeights += helicalConeWeight_vox(v_val + iturn * v_val_shift);
            }

            const float v_val_conj = (z - (phi_cur_conj * T_g.w + startVals_g.w)) * R_minus_x_dot_theta_inv_conj;
            const float v_val_shift_conj = neg_twoPI_pitch * R_minus_x_dot_theta_inv_conj;

            const float v_bound_A_conj = (v_val_shift_conj > 0.0f) ? (v_min - v_val_conj) * R_minus_x_dot_theta_conj * neg_twoPI_pitch_inv : (v_max - v_val_conj) * R_minus_x_dot_theta_conj * neg_twoPI_pitch_inv;
            const float v_bound_B_conj = (v_val_shift_conj < 0.0f) ? (v_min - v_val_conj) * R_minus_x_dot_theta_conj * neg_twoPI_pitch_inv : (v_max - v_val_conj) * R_minus_x_dot_theta_conj * neg_twoPI_pitch_inv;

            const int N_turns_below_conj = max(int(ceil((d_phi_start - phi_cur_conj) * twoPI_inv)), int(ceil(v_bound_A_conj)));
            const int N_turns_above_conj = min(int(floor((d_phi_end - phi_cur_conj) * twoPI_inv)), int(floor(v_bound_B_conj)));
            for (int iturn = N_turns_below_conj; iturn <= N_turns_above_conj; iturn++)
                sumWeights += helicalConeWeight_vox(v_val_conj + iturn * v_val_shift_conj);

            val += tex3D<float>(g, u_arg, v_arg, L) * backprojectionWeight * centralWeight / (centralWeight + sumWeights);
        }
    }

    const float scalar = T_f.x * T_f.y * T_f.z / (R*T_g.y * T_g.z);
    if (accum)
        f[ind] += val * scalar;
    else
        f[ind] = val * scalar;
}
//#####################################################################################################################
//#####################################################################################################################





__global__ void coneBeamBackprojectorKernel_vox(cudaTextureObject_t g, const int4 N_g, const float4 T_g, const float4 startVals_g, float* f, const int4 N_f, const float4 T_f, const float4 startVals_f, const float R, const float D, const float tau, const float tiltAngle, const float rFOVsq, const float* phis, const int volumeDimensionOrder, bool accum)
{
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = (threadIdx.z + blockIdx.z * blockDim.z) * NUM_SLICES_PER_THREAD;
    if (i >= N_f.x || j >= N_f.y || k >= N_f.z)
        return;

    uint64 ind;
    if (volumeDimensionOrder == 0)
        ind = uint64(i) * uint64(N_f.y * N_f.z) + uint64(j * N_f.z + k);
    else
        ind = uint64(k) * uint64(N_f.y * N_f.x) + uint64(j * N_f.x + i);

    int numZ = min(NUM_SLICES_PER_THREAD, N_f.z - k);

    const float x = i * T_f.x + startVals_f.x;
    const float y = j * T_f.y + startVals_f.y;
    const float z = k * T_f.z + startVals_f.z;
    if (x * x + y * y > rFOVsq)
    {
        if (volumeDimensionOrder == 0)
        {
            for (int k_offset = 0; k_offset < numZ; k_offset++)
                f[ind + uint64(k_offset)] = 0.0f;
        }
        else
        {
            for (int k_offset = 0; k_offset < numZ; k_offset++)
                f[ind + uint64(k_offset) * uint64(N_f.y * N_f.x)] = 0.0f;
        }
        //f[ind] = 0.0f;
        return;
    }

    const float cos_tilt = cos(tiltAngle);
    const float sin_tilt = sin(tiltAngle);

    const float v0_over_Tv = startVals_g.y / T_g.y;
    const float Tz_over_Tv = T_f.z / T_g.y;
    const float v_phi_x_start_num = z / T_g.y;
    const float Tv_inv = 1.0f / T_g.y;
    const float Tu_inv = 1.0f / T_g.z;

    float vals[NUM_SLICES_PER_THREAD];
    for (int k_offset = 0; k_offset < numZ; k_offset++)
        vals[k_offset] = 0.0f;

    for (int l = 0; l < N_g.x; l++)
    {
        const float L = (float)l + 0.5f;
        const float phi = phis[l];
        const float z_source_over_T_v = (phi * T_g.w + startVals_g.w) * Tv_inv;
        const float sin_phi = sin(phi);
        const float cos_phi = cos(phi);

        const float R_minus_x_dot_theta_inv = 1.0f / (R - x * cos_phi - y * sin_phi);

        //const float backprojectionWeight = sqrtf(1.0f + u_val * u_val) * R_minus_x_dot_theta_inv * R_minus_x_dot_theta_inv;
        const float backprojectionWeight = R_minus_x_dot_theta_inv * R_minus_x_dot_theta_inv;

        if (tiltAngle == 0.0f)
        {
            const float u_val = (cos_phi * y - sin_phi * x + tau) * R_minus_x_dot_theta_inv;
            const float u_arg = (u_val - startVals_g.z) * Tu_inv + 0.5f;

            const float v_phi_x_step_A = Tz_over_Tv * R_minus_x_dot_theta_inv;
            const float v_phi_x_first = (v_phi_x_start_num - z_source_over_T_v) * R_minus_x_dot_theta_inv - v0_over_Tv + 0.5f;
            for (int k_offset = 0; k_offset < numZ; k_offset++)
            {
                const float v_arg = (v_phi_x_first + k_offset * v_phi_x_step_A + v0_over_Tv - 0.5f) * T_g.y;
                vals[k_offset] += tex3D<float>(g, u_arg, v_phi_x_first + k_offset * v_phi_x_step_A, L) * backprojectionWeight * sqrtf(1.0f + u_val * u_val + v_arg * v_arg);
            }
        }
        else
        {
            const float x_dot_theta_perp = cos_phi * y - sin_phi * x + tau;
            for (int k_offset = 0; k_offset < numZ; k_offset++)
            {
                const float u_val = (x_dot_theta_perp * cos_tilt + (z+k_offset*T_f.z) * sin_tilt) * R_minus_x_dot_theta_inv;
                const float v_val = ((z + k_offset * T_f.z) * cos_tilt - x_dot_theta_perp * sin_tilt) * R_minus_x_dot_theta_inv;

                vals[k_offset] += tex3D<float>(g, (u_val - startVals_g.z) * Tu_inv + 0.5f, (v_val - startVals_g.y) * Tv_inv + 0.5f, L) * backprojectionWeight * sqrtf(1.0f + u_val * u_val + v_val * v_val);
            }
        }
    }

    //const float scalar = T_f.x * R * R;
    const float scalar = T_f.x * T_f.y * T_f.z / (T_g.y * T_g.z);
    if (volumeDimensionOrder == 0)
    {
        for (int k_offset = 0; k_offset < numZ; k_offset++)
        {
            if (accum)
                f[ind + uint64(k_offset)] += vals[k_offset] * scalar;
            else
                f[ind + uint64(k_offset)] = vals[k_offset] * scalar;
        }
    }
    else
    {
        for (int k_offset = 0; k_offset < numZ; k_offset++)
        {
            if (accum)
                f[ind + uint64(k_offset) * uint64(N_f.y * N_f.x)] += vals[k_offset] * scalar;
            else
                f[ind + uint64(k_offset) * uint64(N_f.y * N_f.x)] = vals[k_offset] * scalar;
        }
    }
}









bool backproject_VD(float *g, float *&f, parameters* params, bool data_on_cpu)
{
    return backproject_VD(g, f, params, data_on_cpu, data_on_cpu);
}

bool backproject_VD(float *g, float *&f, parameters* params, bool data_on_cpu, bool volume_on_cpu, bool accum)
{
    if (g == NULL || f == NULL || params == NULL || params->allDefined() == false)
        return false;
    if (params->geometry != parameters::CONE || params->detectorType != parameters::FLAT)
    {
        fprintf(stderr, "Error: voxel-driven backprojection only supports cone-beam geometry with a flat-panel detector.\n");
        return false;
    }

    LOG(logDEBUG, "backprojectors_VD", "backproject_VD") << "Performing voxel-based backprojection..." << std::endl;

    cudaSetDevice(params->whichGPU);
    cudaError_t cudaStatus;

    float* dev_f = 0;

    //////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    // Allocate volume data on GPU
    int4 N_f; float4 T_f; float4 startVal_f;
    setVolumeGPUparams(params, N_f, T_f, startVal_f);

    if (volume_on_cpu)
    {
        if ((cudaStatus = cudaMalloc((void**)&dev_f, params->volumeData_numberOfElements() * sizeof(float))) != cudaSuccess)
        {
            fprintf(stderr, "cudaMalloc(volume) failed!\n");
        }
    }
    else
        dev_f = f;

    float* dev_phis = copyAngleArrayToGPU(params);

    int4 N_g; float4 T_g; float4 startVal_g;
    setProjectionGPUparams(params, N_g, T_g, startVal_g, true);
    
    float rFOVsq = params->rFOV()*params->rFOV();

    cudaTextureObject_t d_data_txt = NULL;
    cudaArray* d_data_array = NULL;

    if (data_on_cpu)
        d_data_array = loadTexture_from_cpu(d_data_txt, g, N_g, params->doExtrapolation, true);
    else
        d_data_array = loadTexture(d_data_txt, g, N_g, params->doExtrapolation, true);
    
    // Call Kernel
    dim3 dimBlock = setBlockSize(N_f);
    dim3 dimGrid = setGridSize(N_f, dimBlock);

    int4 N_f_mod = make_int4(N_f.x, N_f.y, int(ceil(float(N_f.z)/float(NUM_SLICES_PER_THREAD))), N_f.w);
    dim3 dimBlock_slab = setBlockSize(N_f_mod);
    dim3 dimGrid_slab = setGridSize(N_f_mod, dimBlock_slab);
    if (params->helicalPitch != 0.0 && params->doWeightedBackprojection == true)
    {
        float q_helical = float(params->helicalFBPWeight);
        float weightFcnParameter = float(-2.0 / ((1.0 - q_helical) * (1.0 - q_helical)));
        float weightFcnTransition = float((q_helical + 1.0) / 2.0);
        float v_min_inv = float((params->v(0) - 0.5 * params->pixelHeight) / params->sdd);
        v_min_inv = float(1.0 / v_min_inv);
        float v_max_inv = float((params->v(params->numRows - 1) + 0.5 * params->pixelHeight) / params->sdd);
        v_max_inv = float(1.0 / v_max_inv);
        float phi_start = params->get_phi_start();
        float phi_end = params->get_phi_end();

        cudaMemcpyToSymbol(d_q_helical, &q_helical, sizeof(float));
        cudaMemcpyToSymbol(d_v_min_inv, &v_min_inv, sizeof(float));
        cudaMemcpyToSymbol(d_v_max_inv, &v_max_inv, sizeof(float));
        cudaMemcpyToSymbol(d_weightFcnTransition, &weightFcnTransition, sizeof(float));
        cudaMemcpyToSymbol(d_weightFcnParameter, &weightFcnParameter, sizeof(float));
        cudaMemcpyToSymbol(d_phi_start, &phi_start, sizeof(float));
        cudaMemcpyToSymbol(d_phi_end, &phi_end, sizeof(float));

        coneBeamWeightedHelicalBackprojectorKernel_vox <<< dimGrid, dimBlock >>> (d_data_txt, N_g, T_g, startVal_g, dev_f, N_f, T_f, startVal_f, params->sod, params->sdd, params->tau, rFOVsq, dev_phis, params->volumeDimensionOrder, accum);
    }
    else
    {
        coneBeamBackprojectorKernel_vox <<< dimGrid_slab, dimBlock_slab >>> (d_data_txt, N_g, T_g, startVal_g, dev_f, N_f, T_f, startVal_f, params->sod, params->sdd, params->tau, params->tiltAngle*PI/180.0, rFOVsq, dev_phis, params->volumeDimensionOrder, accum);
    }

    // pull result off GPU
    cudaStatus = cudaDeviceSynchronize();
    if (cudaStatus != cudaSuccess)
    {
        fprintf(stderr, "kernel failed!\n");
        fprintf(stderr, "error name: %s\n", cudaGetErrorName(cudaStatus));
        fprintf(stderr, "error msg: %s\n", cudaGetErrorString(cudaStatus));
    }
    if (volume_on_cpu)
        pullVolumeDataFromGPU(f, params, dev_f, params->whichGPU);
    else
        f = dev_f;

    // Clean up
    cudaFreeArray(d_data_array);
    cudaDestroyTextureObject(d_data_txt);
    cudaFree(dev_phis);

    if (volume_on_cpu)
    {
        if (dev_f != 0)
            cudaFree(dev_f);
    }
    return true;
}



