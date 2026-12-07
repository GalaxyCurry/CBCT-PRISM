#include "MonoenergeticProjector.h"

#include "DetectorModel.h"
#include "DeterministicRandom.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace simulation {
namespace {

/// 只做逐像素 Poisson 抽样；与 `applyDetectorModel` 中泊松噪声共用同一 (seed, index) 随机序列
void applyPoissonOnly(DrProjection* projection,
                      double incidentPhotonsPerPixel,
                      std::uint32_t seed)
{
    
    float minTransmission = 1.0f;
    for (std::size_t index = 0; index < projection->transmission.size(); ++index)
    {
        const double expectedPhotons = std::max(
            0.0, static_cast<double>(projection->transmission[index]) * incidentPhotonsPerPixel);
        std::mt19937 generator(mixSeed(seed, index));
        std::poisson_distribution<long long> poisson(expectedPhotons);
        const double measuredPhotons = static_cast<double>(poisson(generator));

        const float transmission = static_cast<float>(measuredPhotons / incidentPhotonsPerPixel);
        projection->transmission[index] = transmission;
        minTransmission = std::min(minTransmission, transmission);
    }
    projection->minTransmission = minTransmission;
}

/// DrProjection → SpectralProjection：
/// 补上 photonCounts（T·I0）与 effectiveMuPerMm（−ln(T)/L；单能无噪声时应恒等于 μ）。
void drToSpectral(const DrProjection& dr,
                  double incidentPhotonsPerPixel,
                  double referenceEnergyKeV,
                  SpectralProjection* projection)
{
    projection->width = dr.width;
    projection->height = dr.height;
    projection->lineIntegralMm = dr.lineIntegralMm;
    projection->transmission = dr.transmission;
    projection->maxLineIntegralMm = dr.maxLineIntegralMm;
    projection->minTransmission = dr.minTransmission;
    projection->meanEnergyKeV = referenceEnergyKeV;

    const std::size_t pixelCount = dr.transmission.size();
    projection->photonCounts.resize(pixelCount);
    projection->effectiveMuPerMm.assign(pixelCount, 0.0f);

    for (std::size_t index = 0; index < pixelCount; ++index)
    {
        const double transmission = static_cast<double>(dr.transmission[index]);
        projection->photonCounts[index] = static_cast<std::uint32_t>(std::lround(std::max(0.0, transmission * incidentPhotonsPerPixel)));

        const double lengthMm = static_cast<double>(dr.lineIntegralMm[index]);
        if (lengthMm > 1e-6 && transmission > 0.0)
        {
            projection->effectiveMuPerMm[index] = static_cast<float>(-std::log(transmission) / lengthMm);
        }
    }
}

} // namespace

DrProjection projectConeBeam(const VoxelGrid& grid,
                             const ConeBeamView& view,
                             const ProjectionParameters& parameters,
                             std::string* error)
{
    DrProjection projection;

    const PathLengthField field = computePathLengths(grid, view, error);
    if (!field.isValid())
    {
        return projection;
    }

    projection.width = field.width;
    projection.height = field.height;
    projection.lineIntegralMm = field.lengthsMm;
    projection.transmission.resize(field.lengthsMm.size());
    for (size_t index = 0; index < field.lengthsMm.size(); ++index)
    {
        projection.transmission[index] = static_cast<float>(
            parameters.incidentIntensity * std::exp(-parameters.attenuationPerMm * field.lengthsMm[index]));
    }

    const auto maxIt = std::max_element(projection.lineIntegralMm.begin(),
                                        projection.lineIntegralMm.end());
    const auto minIt = std::min_element(projection.transmission.begin(),
                                        projection.transmission.end());
    projection.maxLineIntegralMm = maxIt != projection.lineIntegralMm.end() ? *maxIt : 0.0f;
    projection.minTransmission = minIt != projection.transmission.end() ? *minIt : 1.0f;
    return projection;
}






SpectralProjection projectConeBeamMonoenergetic(const VoxelGrid& grid,
                                                const ConeBeamView& view,
                                                const MonoenergeticProjectionOptions& options,
                                                std::string* error)
{
    SpectralProjection projection;

    ProjectionParameters parameters;
    parameters.attenuationPerMm = options.attenuationPerMm;
    parameters.incidentIntensity = options.incidentIntensity;

    DrProjection dr;
    if (options.route == ProjectionRoute::Attenuation)
    {
        // 路线B：transmission = exp(-∫ μ ds)
        const AttenuationIntegralField field = computeAttenuationIntegrals(grid, view, error);
        if (!field.isValid())
        {
            return projection;
        }
        dr.width = field.width;
        dr.height = field.height;
        dr.lineIntegralMm = field.lengthMm;
        dr.transmission.resize(field.muLineIntegralMm.size());
        for (std::size_t i = 0; i < field.muLineIntegralMm.size(); ++i)
        {
            dr.transmission[i] =
                static_cast<float>(std::exp(-static_cast<double>(field.muLineIntegralMm[i])));
        }
        const auto maxIt = std::max_element(dr.lineIntegralMm.begin(), dr.lineIntegralMm.end());
        const auto minIt = std::min_element(dr.transmission.begin(), dr.transmission.end());
        dr.maxLineIntegralMm = (maxIt != dr.lineIntegralMm.end()) ? *maxIt : 0.0f;
        dr.minTransmission = (minIt != dr.transmission.end()) ? *minIt : 1.0f;
    }
    else
    {
        dr = projectConeBeam(grid, view, parameters, error);
        if (!dr.isValid())
        {
            return projection;
        }
    }

    //   enabled  → 探测器链：散射 → PSF → Poisson（可选）→ 串扰 → 电子学噪声
    //   !enabled → 仅逐像素 Poisson（enableNoise=false 时完全无噪）
    if (options.detector.enabled)
    {
        
        if (!applyDetectorModelToDr(&dr, options.detector,
                                    options.incidentPhotonsPerPixel,
                                    options.enableNoise, options.seed, error))
        {
            return projection;
        }
    }
    else if (options.enableNoise)
    {
        applyPoissonOnly(&dr, options.incidentPhotonsPerPixel, options.seed);
    }

    drToSpectral(dr, options.incidentPhotonsPerPixel, options.referenceEnergyKeV, &projection);
    return projection;
}

} // namespace simulation
