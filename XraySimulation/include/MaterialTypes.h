#pragma once

namespace precisioncbct::simulation {

/// 材料种类。

enum class Material
{
    Water = 0,
    CorticalBone,
    PMMA,
    Air,
    Aluminum,
};

inline constexpr int kMaterialCount = 5;

} // namespace precisioncbct::simulation