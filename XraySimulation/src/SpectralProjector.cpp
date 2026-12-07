#include "SpectralProjector.h"

#include "AttenuationTable.h"
#include "CpuProjector.h"
#include "DetectorModel.h"
#include "DeterministicRandom.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <thread>

namespace simulation {
namespace {

template <typename RowFn>
void parallelRows(int rowCount, RowFn&& rowFn)
{
    unsigned int threadCount = std::thread::hardware_concurrency();
    if (threadCount == 0)
    {
        threadCount = 1;
    }
    threadCount = std::min<unsigned int>(threadCount, static_cast<unsigned int>(std::max(rowCount, 1)));

    if (threadCount <= 1)
    {
        rowFn(0, rowCount);
        return;
    }

    std::vector<std::thread> workers;
    workers.reserve(threadCount);
    const int rowsPerThread = (rowCount + static_cast<int>(threadCount) - 1)
                              / static_cast<int>(threadCount);
    for (unsigned int i = 0; i < threadCount; ++i)
    {
        const int firstRow = static_cast<int>(i) * rowsPerThread;
        const int lastRow = std::min(firstRow + rowsPerThread, rowCount);
        if (firstRow >= lastRow)
        {
            break;
        }
        workers.emplace_back(rowFn, firstRow, lastRow);
    }
    for (std::thread& worker : workers)
    {
        worker.join();
    }
}

} // namespace

SpectralProjection projectConeBeamSpectral(const VoxelGrid& grid,
                                           const ConeBeamView& view,
                                           const SpectralProjectionOptions& options,
                                           std::string* error)
{
    SpectralProjection projection;
    const XRaySpectrum& spectrum = *options.precomputedSpectrum;
    const auto& bins = spectrum.bins();
    const double i0 = options.incidentPhotonsPerPixel;
    projection.meanEnergyKeV = spectrum.meanEnergyKeV();

    std::vector<float> lineLengthMm;

    if (options.route == ProjectionRoute::Attenuation)
    {
        // ===== 路线B：逐体素 μ 线积分 + 材料能量依赖缩放 =====
        const AttenuationIntegralField field = computeAttenuationIntegrals(grid, view, error);
        if (!field.isValid())
        {
            return projection;
        }

        projection.width = field.width;
        projection.height = field.height;
        lineLengthMm = field.lengthMm;

        const std::size_t pixelCount = field.muLineIntegralMm.size();
        projection.lineIntegralMm = field.lengthMm;
        projection.transmission.assign(pixelCount, 1.0f);
        projection.photonCounts.assign(pixelCount, 0u);
        projection.effectiveMuPerMm.assign(pixelCount, 0.0f);

        const double referenceEnergyKeV = spectrum.meanEnergyKeV();
        const double muRefMaterial = linearAttenuationPerMm(options.material, referenceEnergyKeV);
        if (!(muRefMaterial > 0.0))
        {
            if (error) { *error = "路线B：参考能量下材料衰减系数必须 > 0"; }
            return SpectralProjection{};
        }
        std::vector<double> binScale(bins.size(), 1.0);
        for (std::size_t b = 0; b < bins.size(); ++b)
        {
            binScale[b] = linearAttenuationPerMm(options.material, bins[b].energyKeV) / muRefMaterial;
        }

        parallelRows(projection.height, [&](int firstRow, int lastRow) {
            for (int row = firstRow; row < lastRow; ++row)
            {
                for (int column = 0; column < projection.width; ++column)
                {
                    const std::size_t index = static_cast<std::size_t>(row) * projection.width + column;
                    const double muIntegral = static_cast<double>(field.muLineIntegralMm[index]);
                    double weighted = 0.0;
                    for (std::size_t b = 0; b < bins.size(); ++b)
                    {
                        weighted += bins[b].weight * std::exp(-muIntegral * binScale[b]);
                    }
                    projection.transmission[index] = static_cast<float>(weighted);
                    projection.photonCounts[index] = static_cast<std::uint32_t>(std::lround(i0 * weighted));
                }
            }
        });
    }
    else
    {
        // ===== 路线A：材料标签 + 各材料 μ(E) + 各材料路径长度 =====
        const bool multiMaterial = (options.labeling != nullptr && options.labeling->isValid());
        const std::vector<Material> materials = multiMaterial ? options.labeling->materials
                                                              : std::vector<Material>{options.material};
        const int labelCount = static_cast<int>(materials.size());
        if (labelCount < 1 || labelCount > kMaxTrackedMaterials)
        {
            if (error) { *error = "材料层数超出支持范围（1..4）"; }
            return projection;
        }

        std::vector<float> totalLengths;
        std::vector<std::array<float, kMaxTrackedMaterials>> materialLengths;
        int width = 0;
        int height = 0;

        if (multiMaterial)
        {
            const MaterialPathLengthField field = computeMaterialPathLengths(grid, view, labelCount, error);
            if (!field.isValid())
            {
                return projection;
            }
            width = field.width;
            height = field.height;
            materialLengths = field.lengthsMm;
            totalLengths.assign(materialLengths.size(), 0.0f);
            for (std::size_t i = 0; i < materialLengths.size(); ++i)
            {
                float sum = 0.0f;
                for (int m = 0; m < labelCount; ++m)
                {
                    sum += materialLengths[i][static_cast<std::size_t>(m)];
                }
                totalLengths[i] = sum;
            }
        }
        else
        {
            const PathLengthField field = computePathLengths(grid, view, error);
            if (!field.isValid())
            {
                return projection;
            }
            width = field.width;
            height = field.height;
            totalLengths = field.lengthsMm;
            materialLengths.assign(totalLengths.size(),
                                   std::array<float, kMaxTrackedMaterials>{0.0f, 0.0f, 0.0f, 0.0f});
            for (std::size_t i = 0; i < totalLengths.size(); ++i)
            {
                materialLengths[i][0] = totalLengths[i];
            }
        }

        projection.width = width;
        projection.height = height;
        lineLengthMm = totalLengths;
        const std::size_t pixelCount = totalLengths.size();
        projection.lineIntegralMm = totalLengths;
        projection.transmission.assign(pixelCount, 1.0f);
        projection.photonCounts.assign(pixelCount, 0u);
        projection.effectiveMuPerMm.assign(pixelCount, 0.0f);

        std::vector<std::array<double, kMaxTrackedMaterials>> binMu(bins.size());
        for (std::size_t b = 0; b < bins.size(); ++b)
        {
            binMu[b] = {0.0, 0.0, 0.0, 0.0};
            for (int m = 0; m < labelCount; ++m)
            {
                binMu[b][static_cast<std::size_t>(m)] =
                    linearAttenuationPerMm(materials[static_cast<std::size_t>(m)], bins[b].energyKeV);
            }
        }

        parallelRows(height, [&](int firstRow, int lastRow) {
            for (int row = firstRow; row < lastRow; ++row)
            {
                for (int column = 0; column < width; ++column)
                {
                    const std::size_t index = static_cast<std::size_t>(row) * width + column;
                    const auto& lengths = materialLengths[index];
                    double weighted = 0.0;
                    for (std::size_t b = 0; b < bins.size(); ++b)
                    {
                        double opticalDepth = 0.0;
                        for (int m = 0; m < labelCount; ++m)
                        {
                            opticalDepth += binMu[b][static_cast<std::size_t>(m)]
                                            * lengths[static_cast<std::size_t>(m)];
                        }
                        weighted += bins[b].weight * std::exp(-opticalDepth);
                    }
                    projection.transmission[index] = static_cast<float>(weighted);
                    projection.photonCounts[index] = static_cast<std::uint32_t>(std::lround(i0 * weighted));
                }
            }
        });
    }

    if (projection.transmission.empty())
    {
        return projection;
    }

    // ===== 共享尾部：探测器模型 / Poisson 噪声 =====
    if (options.detector.enabled)
    {
        if (!applyDetectorModel(&projection, options.detector, i0, options.enableNoise,
                               options.seed, error))
        {
            return SpectralProjection{};
        }
    }
    else if (options.enableNoise)
    {
        parallelRows(projection.height, [&](int firstRow, int lastRow) {
            for (int row = firstRow; row < lastRow; ++row)
            {
                for (int column = 0; column < projection.width; ++column)
                {
                    const std::size_t index = static_cast<std::size_t>(row) * projection.width + column;
                    const double expectedPhotons = static_cast<double>(projection.transmission[index]) * i0;
                    std::mt19937 generator(mixSeed(options.seed, index));
                    std::poisson_distribution<std::uint32_t> poisson(std::max(0.0, expectedPhotons));
                    const double measuredPhotons = static_cast<double>(poisson(generator));
                    projection.photonCounts[index] = static_cast<std::uint32_t>(std::lround(measuredPhotons));
                    projection.transmission[index] = static_cast<float>(measuredPhotons / i0);
                }
            }
        });
    }

    // ===== 等效 μ_eff（束硬化指标）与统计量 =====
    for (std::size_t index = 0; index < projection.transmission.size(); ++index)
    {
        const double lengthMm = (index < lineLengthMm.size()) ? static_cast<double>(lineLengthMm[index]) : 0.0;
        const double measuredPhotons = static_cast<double>(projection.transmission[index]) * i0;
        if (lengthMm > 1e-6)
        {
            projection.effectiveMuPerMm[index] =
                static_cast<float>(-std::log(std::max(measuredPhotons, 1e-9) / i0) / lengthMm);
        }
    }

    const auto maxIt = std::max_element(projection.lineIntegralMm.begin(), projection.lineIntegralMm.end());
    const auto minTIt = std::min_element(projection.transmission.begin(), projection.transmission.end());
    projection.maxLineIntegralMm = (maxIt != projection.lineIntegralMm.end()) ? *maxIt : 0.0f;
    projection.minTransmission = (minTIt != projection.transmission.end()) ? *minTIt : 1.0f;
    return projection;
}

} // namespace simulation
