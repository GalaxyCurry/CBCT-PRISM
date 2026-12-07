#include "AttenuationTable.h"
#include "MonoenergeticProjector.h"
#include "SimulationConfig.h"
#include "SpectralProjector.h"
#include "TiffStack.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace simulation {
namespace {

std::filesystem::path outputPath(const std::filesystem::path& base,
                                 const std::string& suffix)
{
    std::filesystem::path result = base;
    const std::filesystem::path extension = result.extension();
    if (!extension.empty())
    {
        result.replace_extension();
    }
    result += suffix + ".tif";
    return result;
}

bool buildVoxelGrid(const TiffVolume& volume,
                    const SimulationConfig& config,
                    VoxelGrid* grid,
                    MaterialLabeling* labeling,
                    std::string* error)
{
    if (grid == nullptr || labeling == nullptr)
    {
        if (error) { *error = "voxel grid or labeling is null"; }
        return false;
    }

    grid->dimensions = volume.dimensions;
    grid->spacingMm = config.spacingMm;
    grid->originMm = config.originMm;
    if (config.centerVolume)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            grid->originMm[axis] =
                -0.5 * volume.dimensions[axis] * config.spacingMm[axis];
        }
    }
    labeling->materials.clear();

    // 路线B：直接使用逐体素衰减系数（灰度→μ），忽略材料标签
    if (config.projectionRoute == ProjectionRoute::Attenuation)
    {
        grid->attenuationPerMm.resize(volume.voxels.size());
        const double scale = config.attenuationScale;
        const double cutoff = config.attenuationAirCutoff;
        for (std::size_t i = 0; i < volume.voxels.size(); ++i)
        {
            const double value = static_cast<double>(volume.voxels[i]);
            double mu = value * scale;
            if (value < cutoff || mu < 0.0)
            {
                mu = 0.0;
            }
            grid->attenuationPerMm[i] = static_cast<float>(mu);
        }
        return true;
    }

    grid->image.resize(volume.voxels.size(), 0);

    // 路线A：按强度阈值把浮点衰减体直接分割成材料标签
    //   value >= boneLowerThreshold        -> 骨骼 label 2 (CorticalBone)
    //   airUpperThreshold <= value < bone   -> 水   label 1 (Water)
    //   value <  airUpperThreshold          -> 空气 label 0（背景，不参与衰减跟踪）
    if (config.segmentationEnabled)
    {
        labeling->materials.clear();
        labeling->materials.push_back(Material::Water);        // label 1
        labeling->materials.push_back(Material::CorticalBone); // label 2

        const double airUpper = config.airUpperThreshold;
        const double boneLower = config.boneLowerThreshold;
        for (std::size_t i = 0; i < volume.voxels.size(); ++i)
        {
            const double value = static_cast<double>(volume.voxels[i]);
            std::uint8_t label = 0;                 // 空气
            if (value >= boneLower)
            {
                label = 2;                          // 骨骼
            }
            else if (value >= airUpper)
            {
                label = 1;                          // 水/软组织
            }
            grid->image[i] = label;
        }
        return true;
    }

    if (config.inputMaterials.empty())
    {
        for (std::size_t i = 0; i < volume.voxels.size(); ++i)
        {
            grid->image[i] = volume.voxels[i] == 0 ? 0 : 1;
        }
        labeling->materials.clear();
        return true;
    }

    labeling->materials.clear();
    std::map<std::uint16_t, std::uint8_t> labelByValue;
    for (const InputMaterial& inputMaterial : config.inputMaterials)
    {
        const std::uint8_t label = static_cast<std::uint8_t>(labeling->materials.size() + 1);
        labeling->materials.push_back(inputMaterial.material);
        labelByValue.emplace(inputMaterial.intensityValue, label);
    }

    std::size_t unmatched = 0;
    float firstUnmatched = 0.0f;
    for (std::size_t i = 0; i < volume.voxels.size(); ++i)
    {
        const float value = volume.voxels[i];
        if (value == 0)
        {
            continue;
        }
        const bool isIntegerLabel = value >= 1.0f && value <= 65535.0f
                                    && std::floor(value) == value;
        const auto label = isIntegerLabel
                               ? labelByValue.find(static_cast<std::uint16_t>(value))
                               : labelByValue.end();
        if (label == labelByValue.end())
        {
            if (unmatched == 0) { firstUnmatched = value; }
            ++unmatched;
            continue;
        }
        grid->image[i] = label->second;
    }
    if (unmatched > 0)
    {
        if (error)
        {
            *error = "TIFF 中有 " + std::to_string(unmatched)
                     + " 个体素值未在 <Materials> 中配置；首个未配置值为 "
                     + std::to_string(firstUnmatched);
        }
        return false;
    }
    return true;
}

bool createOutputDirectories(const std::filesystem::path& base, std::string* error)
{
    const std::filesystem::path parent = base.parent_path();
    if (parent.empty())
    {
        return true;
    }
    std::error_code fileError;
    std::filesystem::create_directories(parent, fileError);
    if (fileError)
    {
        if (error) { *error = "cannot create output directory " + parent.string() + ": " + fileError.message(); }
        return false;
    }
    return true;
}











bool runSimulation(const std::filesystem::path& configPath)
{
    std::string error;
    SimulationConfig config;
    if (!loadSimulationConfig(configPath, &config, &error))
    {
        std::cerr << "config fault: " << error << '\n';
        return false;
    }

    TiffVolume input;
    if (!readTiffVolume(config.volumeFile, &input, &error))
    {
        std::cerr << "input tiff error: " << error << '\n';
        return false;
    }
    VoxelGrid grid;
    MaterialLabeling labeling;
    if (!buildVoxelGrid(input, config, &grid, &labeling, &error))
    {
        std::cerr << "volume data error: " << error << '\n';
        return false;
    }

    std::vector<float>().swap(input.voxels); // 原始体数据已用完，释放以降低峰值内存
    const bool spectralMode = (config.projectionMode == ProjectionMode::Spectral);
    const XRaySpectrum spectrum = spectralMode ? XRaySpectrum::generate(config.spectrum)
                                               : XRaySpectrum{};
    if (spectralMode && !spectrum.isValid())
    {
        std::cerr << "Spectrum generation failed, please check the Spectrum parameters\n";
        return false;
    }

    double monoAttenuationPerMm = 0.0;
    if (!spectralMode)
    {
        monoAttenuationPerMm = linearAttenuationPerMm(config.material, config.monoEnergyKeV);
        if (!(monoAttenuationPerMm > 0.0))
        {
            std::cerr << "Invalid monoenergetic attenuation, check Physics.material / monoEnergyKeV\n";
            return false;
        }
    }

    const std::filesystem::path transmissionPath = outputPath(config.outputBase, "_transmission");
    const std::filesystem::path effectiveMuPath = outputPath(config.outputBase, "_effective_mu");
    const std::filesystem::path lineIntegralPath = outputPath(config.outputBase, "_line_integral");
    const std::filesystem::path photonCountPath = outputPath(config.outputBase, "_photon_counts");
    if (!createOutputDirectories(config.outputBase, &error))
    {
        std::cerr << "Output error: " << error << '\n';
        return false;
    }

    TiffStackWriter transmissionWriter;
    TiffStackWriter effectiveMuWriter;
    TiffStackWriter lineIntegralWriter;
    TiffStackWriter photonCountWriter;
    const ConeBeamView baseView = config.geometry;
    if (!transmissionWriter.open(transmissionPath, baseView.columns, baseView.rows, true, &error)
        || !effectiveMuWriter.open(effectiveMuPath, baseView.columns, baseView.rows, true, &error)
        || !lineIntegralWriter.open(lineIntegralPath, baseView.columns, baseView.rows, true, &error)
        || !photonCountWriter.open(photonCountPath, baseView.columns, baseView.rows, false, &error))
    {
        std::cerr << "Output error: " << error << '\n';
        return false;
    }

    SpectralProjectionOptions spectralOptions;
    spectralOptions.precomputedSpectrum = &spectrum;
    spectralOptions.material = config.material;
    spectralOptions.labeling = labeling.isValid() ? &labeling : nullptr;
    spectralOptions.incidentPhotonsPerPixel = config.incidentPhotonsPerPixel;
    spectralOptions.enableNoise = config.enableNoise;
    spectralOptions.seed = config.seed;
    spectralOptions.detector = config.detector;
    spectralOptions.route = config.projectionRoute;

    MonoenergeticProjectionOptions monoOptions;
    monoOptions.attenuationPerMm = monoAttenuationPerMm;
    monoOptions.incidentPhotonsPerPixel = config.incidentPhotonsPerPixel;
    monoOptions.enableNoise = config.enableNoise;
    monoOptions.seed = config.seed;
    monoOptions.referenceEnergyKeV = config.monoEnergyKeV;
    monoOptions.detector = config.detector;
    monoOptions.route = config.projectionRoute;

    if (spectralMode)
    {
        std::cout << "Voxel size: " << grid.dimensions[0] << " x " << grid.dimensions[1] << " x "
                  << grid.dimensions[2] << ", Spectrum bin count: " << spectrum.binCount()
                  << ", Average energy: " << std::fixed << std::setprecision(2)
                  << spectrum.meanEnergyKeV() << " keV\n";
    }
    else
    {
        std::cout << "Voxel size: " << grid.dimensions[0] << " x " << grid.dimensions[1] << " x "
                  << grid.dimensions[2] << ", Projection mode: monoenergetic, Energy: "
                  << std::fixed << std::setprecision(2) << config.monoEnergyKeV
                  << " keV, Linear attenuation: " << std::setprecision(5)
                  << monoAttenuationPerMm << " /mm\n";
    }

    for (int index = 0; index < config.viewCount; ++index)
    {
        ConeBeamView view = baseView;
        view.angleDeg = config.startAngleDeg + index * config.angleStepDeg;

        SpectralProjection projection;
        if (spectralMode)
        {
            projection = projectConeBeamSpectral(grid, view, spectralOptions, &error);
        }
        else
        {
            projection = projectConeBeamMonoenergetic(grid, view, monoOptions, &error);
        }

        if (!projection.isValid())
        {
            std::cerr << "Angle " << view.angleDeg << "° projection failed: " << error << '\n';
            return false;
        }

        const std::string description = "angleDeg=" + std::to_string(view.angleDeg);
        if (!transmissionWriter.writeFloatPage(projection.transmission, description, &error)
            || !effectiveMuWriter.writeFloatPage(projection.effectiveMuPerMm, description, &error)
            || !lineIntegralWriter.writeFloatPage(projection.lineIntegralMm, description, &error)
            || !photonCountWriter.writeUInt32Page(projection.photonCounts, description, &error))
        {
            std::cerr << "Angle " << view.angleDeg << "° TIFF write failed: " << error << '\n';
            return false;
        }

        std::cout << "Angle " << (index + 1) << '/' << config.viewCount << " ("
                  << view.angleDeg << " degree): Maximum path "
                  << projection.maxLineIntegralMm << " mm, Minimum transmittance "
                  << projection.minTransmission << '\n';
    }

    if (!transmissionWriter.finish(&error) || !effectiveMuWriter.finish(&error) || !lineIntegralWriter.finish(&error) || !photonCountWriter.finish(&error))
    {
        std::cerr << "TIFF write failed: " << error << '\n';
        return false;
    }

    std::cout << "Simulation complete, output files:\n  " << transmissionPath.string()<< '\n';
    return true;
}

} // namespace
} // namespace simulation






int main(int argc, char* argv[])
{
    if (argc > 2)
    {
        std::cerr << "This program takes at most one optional argument (a config.xml path).\n";
        return 2;
    }

    std::error_code pathError;
    const std::filesystem::path executablePath =
        std::filesystem::absolute(std::filesystem::path(argv[0]), pathError);
    if (pathError)
    {
        std::cerr << "Failed to determine the program's directory: " << pathError.message() << '\n';
        return 1;
    }
    std::filesystem::path configPath;
#ifdef XRAY_CONFIG_PATH
    configPath = std::filesystem::path(XRAY_CONFIG_PATH);
    (void)executablePath; 
#else
    configPath = executablePath.parent_path() / ".." / "config.xml";
#endif
    if (argc > 1)
    {
        configPath = std::filesystem::path(argv[1]);
    }
    if (!std::filesystem::is_regular_file(configPath, pathError) || pathError)
    {
        std::cerr << "Failed to find the configuration file: " << configPath.string() << '\n'
                  << "Default config path: XraySimulation/config.xml (or pass a path as argv[1]).\n";
        return 1;
    }
    std::cout << "Read config: " << configPath.string() << '\n';
    return simulation::runSimulation(configPath) ? 0 : 1;
}
