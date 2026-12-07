#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "CpuProjector.h"
#include "DetectorModelParams.h"
#include "XraySpectrum.h"

namespace simulation {

struct InputMaterial
{
    std::uint16_t intensityValue = 0;
    Material material = Material::Water;
};

/// 正向投影模式
enum class ProjectionMode
{
    Spectral,      ///< 多能谱加权（含束硬化；支持多材料）
    Monoenergetic, ///< 单能 μ 投影（projectConeBeamMonoenergetic，最简基线）
};

struct SimulationConfig
{
    std::filesystem::path volumeFile;
    std::filesystem::path outputBase;
    std::array<double, 3> spacingMm{1.0, 1.0, 1.0};
    std::array<double, 3> originMm{0.0, 0.0, 0.0};
    bool centerVolume = true;

    ConeBeamView geometry;
    double startAngleDeg = 0.0;
    double angleStepDeg = 1.0;
    int viewCount = 360;

    SpectrumParameters spectrum;
    ProjectionMode projectionMode = ProjectionMode::Spectral;
    double monoEnergyKeV = 60.0; ///< 单能模式使用的参考能量（keV）
    Material material = Material::Water;
    std::vector<InputMaterial> inputMaterials;
    /// 路线A：按强度阈值把浮点衰减体分割为材料标签（0=空气，1=水，2=骨骼）
    bool segmentationEnabled = false;
    double airUpperThreshold = 0.01;   ///< value < 该值 → 空气(label 0)
    double boneLowerThreshold = 0.05;  ///< value >= 该值 → 骨骼(label 2)，其余 → 水(label 1)
    ProjectionRoute projectionRoute = ProjectionRoute::Segmentation; ///< 路线A(标签) / 路线B(逐体素μ)
    double attenuationScale = 1.0;      ///< 路线B：μ = 灰度值 × scale（1/mm）
    double attenuationAirCutoff = 0.0;  ///< 路线B：灰度值 < 该值 → μ=0（去空气噪声），默认 0=不启用
    double incidentPhotonsPerPixel = 1.0e5;
    bool enableNoise = true;
    std::uint32_t seed = 20261026u;
    DetectorModelOptions detector;
};

bool loadSimulationConfig(const std::filesystem::path& path,
                          SimulationConfig* config,
                          std::string* error);

} // namespace simulation
