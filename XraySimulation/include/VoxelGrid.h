#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "MaterialTypes.h"

namespace precisioncbct::simulation {

/// 规则体素网格。image 以 x 最快、随后 y、最后 z 的顺序存储材料标签；
/// 0 表示空气，1..n 对应 MaterialLabeling::materials。
struct VoxelGrid
{
    std::array<int, 3> dimensions{0, 0, 0};
    std::array<double, 3> originMm{0.0, 0.0, 0.0};
    std::array<double, 3> spacingMm{1.0, 1.0, 1.0};
    std::vector<std::uint8_t> image;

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
        return image.size() == voxelCount;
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

} // namespace precisioncbct::simulation
