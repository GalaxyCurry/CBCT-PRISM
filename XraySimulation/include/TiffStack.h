#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace precisioncbct::simulation {

struct TiffVolume
{
    std::array<int, 3> dimensions{0, 0, 0};
    std::vector<float> voxels;
};

/// 读取未压缩、单通道的 8/16 位无符号或 32 位 IEEE 浮点灰度 TIFF；
/// 多页文件按 z 方向堆叠。
bool readTiffVolume(const std::filesystem::path& path, TiffVolume* volume,
                    std::string* error);

/// 将多视角投影逐页写入未压缩、单通道的 32 位 TIFF 堆栈。
class TiffStackWriter
{
public:
    TiffStackWriter() = default;
    ~TiffStackWriter();

    TiffStackWriter(const TiffStackWriter&) = delete;
    TiffStackWriter& operator=(const TiffStackWriter&) = delete;

    bool open(const std::filesystem::path& path, int width, int height,
              bool floatingPoint, std::string* error);
    bool writeFloatPage(const std::vector<float>& pixels, const std::string& description,
                        std::string* error);
    bool writeUInt32Page(const std::vector<std::uint32_t>& pixels,
                         const std::string& description, std::string* error);
    bool finish(std::string* error);

private:
    struct PageInfo
    {
        std::uint32_t pixelOffset = 0;
        std::string description;
    };

    bool writePageBytes(const std::uint8_t* bytes, std::size_t byteCount,
                        const std::string& description, std::string* error);

    std::fstream m_file;
    std::filesystem::path m_path;
    int m_width = 0;
    int m_height = 0;
    bool m_floatingPoint = false;
    bool m_finished = false;
    std::vector<PageInfo> m_pages;
};

} // namespace precisioncbct::simulation
