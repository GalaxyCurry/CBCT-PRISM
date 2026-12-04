#ifndef __FILTERED_BACKPROJECTION_H
#define __FILTERED_BACKPROJECTION_H

#ifdef WIN32
#pragma once
#endif


#include <stdlib.h>
#include "parameters.h"
#include "projectors.h"



class filteredBackprojection
{
public:
    // Constructor and destructor; these do nothing
    filteredBackprojection();
    ~filteredBackprojection();

    /**
     * \fn          HilbertFilterProjections
     * \brief       Performs a Hilbert filter along each flat-panel cone-beam detector row
     * \param[in]   g, pointer to the projection data
     * \param[in]   params, pointer to the parameters object
     * \param[in]   data_on_cpu, true if data (g) is on the cpu, false if it is on the gpu
     * \param[in]   scalar, an additional scalar applied to the projection data
     * \param[in]   sampleShift, the delay on the Hilbert filter which can be -0.5, 0.0, or 0.5 (+/-0.5 delay results in the smoother filter)
     * \return      true if operation  was sucessful, false otherwise
     */
    bool HilbertFilterProjections(float* g, parameters* params, bool data_on_cpu, float scalar, float sampleShift = 0.0);

    /**
     * \fn          rampFilterProjections
     * \brief       Performs a ramp filter along each flat-panel cone-beam detector row
     * \param[in]   g, pointer to the projection data
     * \param[in]   params, pointer to the parameters object
     * \param[in]   data_on_cpu, true if data (g) is on the cpu, false if it is on the gpu
     * \param[in]   scalar, an additional scalar applied to the projection data
     * \return      true if operation  was sucessful, false otherwise
     */
    bool rampFilterProjections(float* g, parameters* params, bool data_on_cpu, float scalar);

    /**
     * \fn          filterProjections
     * \brief       Filters flat-panel cone-beam projections for FBP reconstruction
     * \param[in]   g, pointer to the projection data
     * \param[in]   params, pointer to the parameters object
     * \param[in]   data_on_cpu, true if data (g) is on the cpu, false if it is on the gpu
     * \param[in]   scalar, an additional scalar applied to the projection data
     * \return      true if operation  was sucessful, false otherwise
     */
    bool filterProjections(float* g, float* g_out, parameters* ctParams, bool data_on_cpu);

    /**
     * \fn          preRampFiltering
     * \brief       Applies pre-ramp weighting for flat-panel cone-beam projections
     * \param[in]   g, pointer to the projection data
     * \param[in]   params, pointer to the parameters object
     * \param[in]   data_on_cpu, true if data (g) is on the cpu, false if it is on the gpu
     * \param[in]   scalar, an additional scalar applied to the projection data
     * \return      true if operation  was sucessful, false otherwise
     */
    bool preRampFiltering(float* g, parameters* ctParams, bool data_on_cpu);

    /**
     * \fn          postRampFiltering
     * \brief       Applies post-ramp weighting for flat-panel cone-beam projections
     * \param[in]   g, pointer to the projection data
     * \param[in]   params, pointer to the parameters object
     * \param[in]   data_on_cpu, true if data (g) is on the cpu, false if it is on the gpu
     * \param[in]   scalar, an additional scalar applied to the projection data
     * \return      true if operation  was sucessful, false otherwise
     */
    bool postRampFiltering(float* g, parameters* ctParams, bool data_on_cpu);

    /**
     * \fn          execute
     * \brief       Performs a flat-panel cone-beam FBP reconstruction
     * \param[in]   g, pointer to the projection data
     * \param[in]   f, pointer to the volume data
     * \param[in]   params, pointer to the parameters object
     * \param[in]   data_on_cpu, true if data (g) is on the cpu, false if it is on the gpu
     * \return      true if operation  was sucessful, false otherwise
     */
    bool execute(float* g, float* f, parameters* params, bool data_on_cpu);

    /**
     * \fn          execute
     * \brief       Performs a flat-panel cone-beam FBP reconstruction
     * \param[in]   g, pointer to the projection data
     * \param[in]   f, pointer to the volume data
     * \param[in]   params, pointer to the parameters object
     * \param[in]   data_on_cpu, true if data (g) is on the cpu, false if it is on the gpu
     * \param[in]   volume_on_cpu, true if volume (f) is on the cpu, false if it is on the gpu
     * \param[in]   accumulate, true if this backprojection is supposed to increment on the volume, false otherwise
     * \return      true if operation  was sucessful, false otherwise
     */
    bool execute(float* g, float* f, parameters* params, bool data_on_cpu, bool volume_on_cpu, bool accumulate = false);

private:

    /**
     * \fn          convolve1D
     * \brief       Applies either a ramp or Hilbert filter along each detector row
     * \param[in]   g, pointer to the projection data
     * \param[in]   params, pointer to the parameters object
     * \param[in]   data_on_cpu, true if data (g) is on the cpu, false if it is on the gpu
     * \param[in]   scalar, an additional scalar applied to the projection data
     * \param[in]   whichFilter, if 0 performs ramp filter, if 1 performs Hilbert filter
     * \param[in]   sampleShift, the delay on the Hilbert filter which can be -0.5, 0.0, or 0.5 (+/-0.5 delay results in the smoother filter)
     * \return      true if operation  was sucessful, false otherwise
     */
    bool convolve1D(float* g, parameters* params, bool data_on_cpu, float scalar, int whichFilter, float sampleShift = 0.0);

    // Instance of the projectors class used for backprojection and weighted backproject
    projectors proj;
};

#endif
