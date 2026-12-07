#pragma once

#include <array>
#include <string>
#include <vector>

#include "ConeBeamView.h"
#include "VoxelGrid.h"

namespace simulation {

/// 单张 DR 投影结果（线积分与透射率，均为行优先 row-major）
struct DrProjection
{
    int width = 0;
    int height = 0;
    std::vector<float> lineIntegralMm; /// 每条射线在物体内的路径长度
    std::vector<float> transmission;   /// I/I0 = exp(-μ·L)，范围 (0,1]
    float maxLineIntegralMm = 0.0f;
    float minTransmission = 1.0f;

    bool isValid() const
    {
        return width > 0 && height > 0
            && lineIntegralMm.size() == static_cast<size_t>(width) * static_cast<size_t>(height);
    }
};


/// 每条射线的「物体内路径长度」场
struct PathLengthField
{
    int width = 0;
    int height = 0;
    std::vector<float> lengthsMm;
    ConeBeamView resolvedView; ///< 已 update() 的几何副本（含源/探测器位姿）

    bool isValid() const
    {
        return width > 0 && height > 0
            && lengthsMm.size() == static_cast<size_t>(width) * static_cast<size_t>(height);
    }
};

/// 计算所有探测器像素的路径长度（多线程 DDA）
PathLengthField computePathLengths(const VoxelGrid& grid,
                                   const ConeBeamView& view,
                                   std::string* error);

/// 谱加权投影最多跟踪的材料层数（外壳 + 内核 + 预留）
inline constexpr int kMaxTrackedMaterials = 4;




/// 每条射线在各材料层内的路径长度（按标签 1..labelCount 分别累计，单位 mm）。
struct MaterialPathLengthField
{
    int width = 0;
    int height = 0;
    int labelCount = 0;
    /// 每个像素对应各标签的路径长度；下标 0 对应标签 1
    std::vector<std::array<float, kMaxTrackedMaterials>> lengthsMm;
    ConeBeamView resolvedView;

    bool isValid() const
    {
        return width > 0 && height > 0 && labelCount > 0
            && lengthsMm.size() == static_cast<size_t>(width) * static_cast<size_t>(height);
    }
};

/// 多材料版本的路径长度计算（labeledGrid.image 的体素值为标签：0=空气，1..n=材料）。
MaterialPathLengthField computeMaterialPathLengths(const VoxelGrid& labeledGrid,
                                                   const ConeBeamView& view,
                                                   int maxLabels,
                                                   std::string* error);



/// 逐体素衰减（路线B）沿射线的线积分结果。
struct AttenuationIntegralField
{
    int width = 0;
    int height = 0;
    std::vector<float> muLineIntegralMm; ///< ∫μ ds（μ 单位 1/mm、ds 单位 mm → 无量纲光学深度）
    std::vector<float> lengthMm;         ///< μ>0 区域的几何长度（mm），用于 μ_eff
    ConeBeamView resolvedView;           ///< 已 update() 的几何副本

    bool isValid() const
    {
        return width > 0 && height > 0
            && muLineIntegralMm.size() == static_cast<size_t>(width) * static_cast<size_t>(height)
            && lengthMm.size() == muLineIntegralMm.size();
    }
};

/// 计算每条射线对「逐体素 μ」的线积分（路线B）；要求 grid.attenuationPerMm 已按体素填充。
AttenuationIntegralField computeAttenuationIntegrals(const VoxelGrid& grid,
                                                     const ConeBeamView& view,
                                                     std::string* error);

} // namespace simulation