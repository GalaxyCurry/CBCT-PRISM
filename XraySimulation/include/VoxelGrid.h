#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "MaterialTypes.h"

namespace simulation {

/// 规则体素网格。image 以 x 最快、随后 y、最后 z 的顺序存储材料标签；
/// 0 表示空气，1..n 对应 MaterialLabeling::materials。
enum class ProjectionRoute
{
    Segmentation = 0, ///< 路线A：材料标签 + 各材料 μ(E)
    Attenuation,      ///< 路线B：逐体素 μ 的线积分
};

struct VoxelGrid
{
    std::array<int, 3> dimensions{0, 0, 0};
    std::array<double, 3> originMm{0.0, 0.0, 0.0};
    std::array<double, 3> spacingMm{1.0, 1.0, 1.0};
    std::vector<std::uint8_t> image;        ///< 路线A：材料标签（0=空气，1..n=材料）
    std::vector<float> attenuationPerMm;    ///< 路线B：逐体素线衰减系数 μ (1/mm)

    bool isValid() const
    {
        if (dimensions[0] <= 0 || dimensions[1] <= 0 || dimensions[2] <= 0
            || spacingMm[0] <= 0.0 || spacingMm[1] <= 0.0 || spacingMm[2] <= 0.0)
        {
            return false;
        }
        const std::size_t voxelCount = static_cast<std::size_t>(dimensions[0])
                                       * static_cast<std::size_t>(dimensions[1])
                                       * static_cast<std::size_t>(dimensions[2]);
        const bool hasLabels = image.size() == voxelCount;
        const bool hasAttenuation = attenuationPerMm.size() == voxelCount;
        return hasLabels || hasAttenuation;
    }
};

struct MaterialLabeling
{
    std::vector<Material> materials;

    bool isValid() const
    {
        return !materials.empty();
    }
};

} // namespace simulation
