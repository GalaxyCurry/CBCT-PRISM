#pragma once

#include <cstdint>
#include <string>

#include "CpuProjector.h"
#include "DetectorModelParams.h"
#include "SpectralProjector.h"

namespace simulation {

/// 单能 DR 投影参数：均匀线衰减系数 + 入射强度。
struct ProjectionParameters
{
    double attenuationPerMm = 0.02;
    double incidentIntensity = 1.0;
};

/// 单能投影链路的完整参数：几何之外的所有输入。
///
/// 与 `SpectralProjectionOptions` 对应：谱模式按能量 bin 加权，
/// 单能模式只用一个 μ，但噪声与探测器链的行为保持一致。
struct MonoenergeticProjectionOptions
{
    double attenuationPerMm = 0.02;         ///< 均匀线衰减系数（1/mm）
    double incidentIntensity = 1.0;         ///< 透射率缩放（通常保持 1）
    ProjectionRoute route = ProjectionRoute::Segmentation; ///< 路线A(标签) / 路线B(逐体素μ)
    double incidentPhotonsPerPixel = 1.0e5; ///< 每像素入射光子数（决定噪声水平）
    bool enableNoise = true;                ///< Poisson 量子噪声
    std::uint32_t seed = 20261026u;         ///< 噪声随机种子（保证可复现）
    double referenceEnergyKeV = 60.0;       ///< 写入 meanEnergyKeV 的参考能量（仅作标注）
    DetectorModelOptions detector;
};

/// 单张 DR 投影（透射率与线积分，均为行优先 row-major）。
///
/// 算法：对每个探测器像素构造一条从焦点到像素中心的射线，在体素索引空间做
/// DDA 遍历（Amanatides & Woo），精确累加射线穿过“内部体素”的长度（mm），
/// 再按 Beer-Lambert 定律 I = I0·exp(-μ·L) 得到 DR。
DrProjection projectConeBeam(const VoxelGrid& grid,
                             const ConeBeamView& view,
                             const ProjectionParameters& parameters,
                             std::string* error);

/// 单能投影完整链路：DR 投影 →（探测器链 | 纯 Poisson）
///
/// - `<Detector><enabled>true</enabled>`：散射 → PSF → Poisson（可选）→ 串扰 → 电子学噪声；
/// - `<Detector><enabled>false</enabled>`：只做逐像素 Poisson（`enableNoise=false` 时完全无噪）。
SpectralProjection projectConeBeamMonoenergetic(const VoxelGrid& grid,
                                                const ConeBeamView& view,
                                                const MonoenergeticProjectionOptions& options,
                                                std::string* error);

} // namespace simulation
