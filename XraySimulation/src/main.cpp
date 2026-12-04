#include "SimulationConfig.h"
#include "SpectralProjector.h"
#include "TiffStack.h"

#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace precisioncbct::simulation {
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
        if (error) { *error = "体素网格输出对象为空"; }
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
    grid->image.resize(volume.voxels.size(), 0);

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
        if (error) { *error = "无法创建输出目录 " + parent.string() + ": " + fileError.message(); }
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

    const XRaySpectrum spectrum = XRaySpectrum::generate(config.spectrum);
    if (!spectrum.isValid())
    {
        std::cerr << "Spectrum generation failed, please check the Spectrum parameters\n";
        return false;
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

    SpectralProjectionOptions options;
    options.spectrum = config.spectrum;
    options.precomputedSpectrum = &spectrum;
    options.material = config.material;
    options.labeling = labeling.isValid() ? &labeling : nullptr;
    options.incidentPhotonsPerPixel = config.incidentPhotonsPerPixel;
    options.enableNoise = config.enableNoise;
    options.seed = config.seed;
    options.detector = config.detector;

    std::cout << "Voxel size: " << grid.dimensions[0] << " x " << grid.dimensions[1] << " x "
              << grid.dimensions[2] << ", Spectrum bin count: " << spectrum.binCount()
              << ", Average energy: " << std::fixed << std::setprecision(2)
              << spectrum.meanEnergyKeV() << " keV\n";

    for (int index = 0; index < config.viewCount; ++index)
    {
        ConeBeamView view = baseView;
        view.angleDeg = config.startAngleDeg + index * config.angleStepDeg;
        SpectralProjection projection = projectConeBeamSpectral(grid, view, options, &error);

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
                  << projection.minTransmission;
    }

    if (!transmissionWriter.finish(&error) || !effectiveMuWriter.finish(&error) || !lineIntegralWriter.finish(&error) || !photonCountWriter.finish(&error))
    {
        std::cerr << "TIFF write failed: " << error << '\n';
        return false;
    }

    std::cout << "Simulation complete, output files:\n  " << transmissionPath.string()
              << "\n  " << effectiveMuPath.string()
              << "\n  " << lineIntegralPath.string()
              << "\n  " << photonCountPath.string() << '\n';
    return true;
}

} // namespace
} // namespace precisioncbct::simulation

int main(int argc, char* argv[])
{
    if (argc != 1)
    {
        std::cerr << "This program doesn't take command-line arguments; please edit the config.xml next to the executable.\n";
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
    const std::filesystem::path configPath = executablePath.parent_path() / "config.xml";
    if (!std::filesystem::is_regular_file(configPath, pathError) || pathError)
    {
        std::cerr << "Failed to find the configuration file: " << configPath.string() << '\n'
                  << "Please ensure config.xml is in the same directory as the executable, or re-run CMake to copy the configuration file.\n";
        return 1;
    }
    std::cout << "Read config: " << configPath.string() << '\n';
    return precisioncbct::simulation::runSimulation(configPath) ? 0 : 1;
}
