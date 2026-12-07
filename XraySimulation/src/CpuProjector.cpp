#include "CpuProjector.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>

namespace simulation {
namespace {

template <typename RowFn>
void parallelForRows(int rowCount, RowFn&& rowFn)
{
    unsigned int threadCount = std::thread::hardware_concurrency();
    if (threadCount == 0)
    {
        threadCount = 1;
    }
    threadCount = std::min<unsigned int>(threadCount,
                                         static_cast<unsigned int>(std::max(rowCount, 1)));
    if (threadCount <= 1)
    {
        rowFn(0, rowCount);
        return;
    }

    std::vector<std::thread> workers;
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

template <typename AddLength>
void traverseGrid(const VoxelGrid& grid,
                  const std::array<double, 3>& source,
                  const std::array<double, 3>& direction,
                  AddLength&& addLength)
{
    double indexOrigin[3];
    double indexDirection[3];
    for (int axis = 0; axis < 3; ++axis)
    {
        indexOrigin[axis] = (source[axis] - grid.originMm[axis]) / grid.spacingMm[axis];
        indexDirection[axis] = direction[axis] / grid.spacingMm[axis];
    }

    double tEnter = 0.0;
    double tExit = std::numeric_limits<double>::max();
    for (int axis = 0; axis < 3; ++axis)
    {
        const double boxMax = static_cast<double>(grid.dimensions[axis]);
        if (std::fabs(indexDirection[axis]) < 1e-12)
        {
            if (indexOrigin[axis] < 0.0 || indexOrigin[axis] > boxMax)
            {
                return;
            }
            continue;
        }

        double t1 = -indexOrigin[axis] / indexDirection[axis];
        double t2 = (boxMax - indexOrigin[axis]) / indexDirection[axis];
        if (t1 > t2)
        {
            std::swap(t1, t2);
        }
        tEnter = std::max(tEnter, t1);
        tExit = std::min(tExit, t2);
        if (tEnter > tExit)
        {
            return;
        }
    }
    if (tExit <= tEnter)
    {
        return;
    }

    int voxel[3];
    int step[3];
    double tNext[3];
    double tDelta[3];
    for (int axis = 0; axis < 3; ++axis)
    {
        const double position = indexOrigin[axis] + tEnter * indexDirection[axis];
        voxel[axis] = std::clamp(static_cast<int>(std::floor(position)),
                                 0, grid.dimensions[axis] - 1);
        step[axis] = (indexDirection[axis] > 0.0) - (indexDirection[axis] < 0.0);
        if (step[axis] == 0)
        {
            tNext[axis] = std::numeric_limits<double>::max();
            tDelta[axis] = std::numeric_limits<double>::max();
        }
        else
        {
            const double boundary = step[axis] > 0
                                        ? static_cast<double>(voxel[axis] + 1)
                                        : static_cast<double>(voxel[axis]);
            tNext[axis] = tEnter + (boundary - position) / indexDirection[axis];
            tDelta[axis] = std::fabs(1.0 / indexDirection[axis]);
        }
    }

    double tCurrent = tEnter;
    const int maxSteps = grid.dimensions[0] + grid.dimensions[1] + grid.dimensions[2] + 8;
    for (int iteration = 0; iteration < maxSteps; ++iteration)
    {
        const double tLeave = std::min({tNext[0], tNext[1], tNext[2], tExit});
        if (tLeave <= tCurrent)
        {
            break;
        }

        const size_t flat = (static_cast<size_t>(voxel[2]) * grid.dimensions[1] + voxel[1])
                            * grid.dimensions[0] + voxel[0];
        addLength(flat, tLeave - tCurrent);
        tCurrent = tLeave;
        if (tLeave >= tExit)
        {
            break;
        }

        const double epsilon = 1e-9 * (1.0 + std::fabs(tLeave));
        bool advanced = false;
        bool leftGrid = false;
        for (int axis = 0; axis < 3; ++axis)
        {
            if (step[axis] == 0 || tNext[axis] > tLeave + epsilon)
            {
                continue;
            }
            voxel[axis] += step[axis];
            if (voxel[axis] < 0 || voxel[axis] >= grid.dimensions[axis])
            {
                leftGrid = true;
                continue;
            }
            tNext[axis] += tDelta[axis];
            advanced = true;
        }
        if (leftGrid || !advanced)
        {
            break;
        }
    }
}

bool resolveView(const VoxelGrid& grid, const ConeBeamView& view,
                 ConeBeamView* resolvedView, std::string* error)
{
    if (!grid.isValid())
    {
        if (error) { *error = "体素网格无效"; }
        return false;
    }
    *resolvedView = view;
    if (!resolvedView->update())
    {
        if (error) { *error = "投影几何参数非法（需满足 0 < SAD < SDD、像素尺寸 > 0、行列数 > 0）"; }
        return false;
    }
    return true;
}

} // namespace

PathLengthField computePathLengths(const VoxelGrid& grid,
                                   const ConeBeamView& view,
                                   std::string* error)
{
    PathLengthField field;
    if (!resolveView(grid, view, &field.resolvedView, error))
    {
        return field;
    }

    field.width = field.resolvedView.columns;
    field.height = field.resolvedView.rows;
    field.lengthsMm.assign(static_cast<size_t>(field.width) * field.height, 0.0f);
    parallelForRows(field.height, [&](int firstRow, int lastRow) {
        for (int row = firstRow; row < lastRow; ++row)
        {
            for (int column = 0; column < field.width; ++column)
            {
                const size_t index = static_cast<size_t>(row) * field.width + column;
                double totalLength = 0.0;
                traverseGrid(grid, field.resolvedView.sourcePositionMm,
                             field.resolvedView.rayDirection(column, row),
                             [&totalLength, &grid](std::size_t flat, double lengthMm) {
                                 if (grid.image[flat] != 0)
                                 {
                                     totalLength += lengthMm;
                                 }
                             });
                field.lengthsMm[index] = static_cast<float>(totalLength);
            }
        }
    });
    return field;
}

MaterialPathLengthField computeMaterialPathLengths(const VoxelGrid& grid,
                                                   const ConeBeamView& view,
                                                   int maxLabels,
                                                   std::string* error)
{
    MaterialPathLengthField field;
    if (maxLabels < 1 || maxLabels > kMaxTrackedMaterials)
    {
        if (error) { *error = "材料标签数量超出支持范围（1..4）"; }
        return field;
    }
    if (!resolveView(grid, view, &field.resolvedView, error))
    {
        return field;
    }

    field.width = field.resolvedView.columns;
    field.height = field.resolvedView.rows;
    field.labelCount = maxLabels;
    field.lengthsMm.assign(static_cast<size_t>(field.width) * field.height,
                            std::array<float, kMaxTrackedMaterials>{0.0f, 0.0f, 0.0f, 0.0f});
    parallelForRows(field.height, [&](int firstRow, int lastRow) {
        for (int row = firstRow; row < lastRow; ++row)
        {
            for (int column = 0; column < field.width; ++column)
            {
                const size_t index = static_cast<size_t>(row) * field.width + column;
                auto& lengths = field.lengthsMm[index];
                traverseGrid(grid, field.resolvedView.sourcePositionMm,
                             field.resolvedView.rayDirection(column, row),
                             [&lengths, maxLabels, &grid](std::size_t flat, double lengthMm) {
                                 const std::uint8_t label = grid.image[flat];
                                 if (label > 0 && label <= maxLabels)
                                 {
                                     lengths[label - 1] += static_cast<float>(lengthMm);
                                 }
                             });
            }
        }
    });
    return field;
}

AttenuationIntegralField computeAttenuationIntegrals(const VoxelGrid& grid,
                                                     const ConeBeamView& view,
                                                     std::string* error)
{
    AttenuationIntegralField field;
    const std::size_t voxelCount = static_cast<std::size_t>(grid.dimensions[0])
                                   * static_cast<std::size_t>(grid.dimensions[1])
                                   * static_cast<std::size_t>(grid.dimensions[2]);
    if (grid.attenuationPerMm.size() != voxelCount)
    {
        if (error) { *error = "路线B需要逐体素衰减场（grid.attenuationPerMm 为空或尺寸不符）"; }
        return field;
    }
    if (!resolveView(grid, view, &field.resolvedView, error))
    {
        return field;
    }

    field.width = field.resolvedView.columns;
    field.height = field.resolvedView.rows;
    const std::size_t pixelCount = static_cast<std::size_t>(field.width) * field.height;
    field.muLineIntegralMm.assign(pixelCount, 0.0f);
    field.lengthMm.assign(pixelCount, 0.0f);

    parallelForRows(field.height, [&](int firstRow, int lastRow) {
        for (int row = firstRow; row < lastRow; ++row)
        {
            for (int column = 0; column < field.width; ++column)
            {
                const std::size_t index = static_cast<std::size_t>(row) * field.width + column;
                double muIntegral = 0.0;
                double lengthMm = 0.0;
                traverseGrid(grid, field.resolvedView.sourcePositionMm,
                             field.resolvedView.rayDirection(column, row),
                             [&muIntegral, &lengthMm, &grid](std::size_t flat, double segmentMm) {
                                 const float mu = grid.attenuationPerMm[flat];
                                 if (mu > 0.0f)
                                 {
                                     muIntegral += static_cast<double>(mu) * segmentMm;
                                     lengthMm += segmentMm;
                                 }
                             });
                field.muLineIntegralMm[index] = static_cast<float>(muIntegral);
                field.lengthMm[index] = static_cast<float>(lengthMm);
            }
        }
    });
    return field;
}

} // namespace simulation
