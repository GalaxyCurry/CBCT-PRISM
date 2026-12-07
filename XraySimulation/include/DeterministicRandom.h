#pragma once

#include <cstddef>
#include <cstdint>

namespace simulation {

/// 以「种子 + 像素序号」构造确定性 RNG 种子。
///
/// 结果只与 (seed, index) 有关，与线程数、调度顺序和调用路径无关，
/// 因此「探测器链里的 Poisson」与「只做 Poisson 的退化路径」能复现同一噪声序列。
inline std::uint32_t mixSeed(std::uint32_t seed, std::size_t index)
{
    std::uint64_t value = static_cast<std::uint64_t>(seed) * 0x9E3779B97F4A7C15ULL
                          + static_cast<std::uint64_t>(index) * 0xBF58476D1CE4E5B9ULL;
    value ^= value >> 30;
    value *= 0xBF58476D1CE4E5B9ULL;
    value ^= value >> 27;
    value *= 0x94D049BB133111EBULL;
    value ^= value >> 31;
    return static_cast<std::uint32_t>(value);
}

} // namespace simulation
