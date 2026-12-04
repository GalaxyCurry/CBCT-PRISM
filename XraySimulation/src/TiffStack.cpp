#include "TiffStack.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>

namespace precisioncbct::simulation {
namespace {

constexpr std::uint64_t kMaxTiffOffset = std::numeric_limits<std::uint32_t>::max();

bool readBytes(std::ifstream& file, std::uint64_t offset, std::uint8_t* bytes,
               std::size_t size)
{
    if (offset > kMaxTiffOffset || size > static_cast<std::size_t>(kMaxTiffOffset - offset))
    {
        return false;
    }
    file.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    file.read(reinterpret_cast<char*>(bytes), static_cast<std::streamsize>(size));
    return file.good();
}

std::uint16_t decode16(const std::uint8_t* data, bool littleEndian)
{
    return littleEndian
               ? static_cast<std::uint16_t>(data[0] | (static_cast<std::uint16_t>(data[1]) << 8))
               : static_cast<std::uint16_t>((static_cast<std::uint16_t>(data[0]) << 8) | data[1]);
}

std::uint32_t decode32(const std::uint8_t* data, bool littleEndian)
{
    if (littleEndian)
    {
        return static_cast<std::uint32_t>(data[0])
               | (static_cast<std::uint32_t>(data[1]) << 8)
               | (static_cast<std::uint32_t>(data[2]) << 16)
               | (static_cast<std::uint32_t>(data[3]) << 24);
    }
    return (static_cast<std::uint32_t>(data[0]) << 24)
           | (static_cast<std::uint32_t>(data[1]) << 16)
           | (static_cast<std::uint32_t>(data[2]) << 8)
           | static_cast<std::uint32_t>(data[3]);
}

void append16(std::vector<std::uint8_t>* data, std::uint16_t value)
{
    data->push_back(static_cast<std::uint8_t>(value & 0xff));
    data->push_back(static_cast<std::uint8_t>((value >> 8) & 0xff));
}

void append32(std::vector<std::uint8_t>* data, std::uint32_t value)
{
    for (unsigned int shift = 0; shift < 32; shift += 8)
    {
        data->push_back(static_cast<std::uint8_t>((value >> shift) & 0xff));
    }
}

bool writeBytes(std::fstream& file, const std::uint8_t* data, std::size_t size)
{
    file.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    return file.good();
}

struct TiffEntry
{
    std::uint16_t tag = 0;
    std::uint16_t type = 0;
    std::uint32_t count = 0;
    std::uint32_t value = 0;
};

} // namespace

bool readTiffVolume(const std::filesystem::path& path, TiffVolume* volume,
                    std::string* error)
{
    if (volume == nullptr)
    {
        if (error) { *error = "TIFF 输出对象为空"; }
        return false;
    }

    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        if (error) { *error = "无法打开输入 TIFF: " + path.string(); }
        return false;
    }

    std::uint8_t header[8];
    if (!readBytes(file, 0, header, sizeof(header)))
    {
        if (error) { *error = "TIFF 文件头不完整: " + path.string(); }
        return false;
    }
    const bool littleEndian = header[0] == 'I' && header[1] == 'I';
    const bool bigEndian = header[0] == 'M' && header[1] == 'M';
    if ((!littleEndian && !bigEndian) || decode16(header + 2, littleEndian) != 42)
    {
        if (error) { *error = "不支持的 TIFF 字节序或格式（需要经典 TIFF）"; }
        return false;
    }

    TiffVolume result;
    std::uint32_t ifdOffset = decode32(header + 4, littleEndian);
    std::size_t pageCount = 0;
    while (ifdOffset != 0)
    {
        if (++pageCount > 100000)
        {
            if (error) { *error = "TIFF 页数超过支持上限"; }
            return false;
        }

        std::uint8_t countBytes[2];
        if (!readBytes(file, ifdOffset, countBytes, sizeof(countBytes)))
        {
            if (error) { *error = "TIFF 图像目录偏移无效"; }
            return false;
        }
        const std::uint16_t entryCount = decode16(countBytes, littleEndian);
        std::vector<std::uint8_t> rawEntries(static_cast<std::size_t>(entryCount) * 12 + 4);
        if (!readBytes(file, static_cast<std::uint64_t>(ifdOffset) + 2,
                       rawEntries.data(), rawEntries.size()))
        {
            if (error) { *error = "TIFF 图像目录不完整"; }
            return false;
        }

        std::uint32_t width = 0;
        std::uint32_t height = 0;
        std::uint16_t bitsPerSample = 0;
        std::uint16_t compression = 1;
        std::uint16_t photometric = 1;
        std::uint16_t samplesPerPixel = 1;
        std::uint16_t planarConfiguration = 1;
        std::uint16_t sampleFormat = 1;
        std::uint16_t orientation = 1;
        std::uint32_t rowsPerStrip = 0;
        std::vector<std::uint32_t> stripOffsets;
        std::vector<std::uint32_t> stripByteCounts;

        for (std::uint16_t i = 0; i < entryCount; ++i)
        {
            const std::uint8_t* entryData = rawEntries.data() + static_cast<std::size_t>(i) * 12;
            TiffEntry entry{decode16(entryData, littleEndian),
                            decode16(entryData + 2, littleEndian),
                            decode32(entryData + 4, littleEndian),
                            decode32(entryData + 8, littleEndian)};
            const std::size_t typeSize = entry.type == 3 ? 2 : (entry.type == 4 ? 4 : 0);
            if (typeSize == 0 || entry.count == 0)
            {
                continue;
            }
            const std::uint64_t byteSize = static_cast<std::uint64_t>(typeSize) * entry.count;
            std::vector<std::uint8_t> values;
            const std::uint8_t* valueData = entryData + 8;
            if (byteSize > 4)
            {
                values.resize(static_cast<std::size_t>(byteSize));
                if (!readBytes(file, entry.value, values.data(), values.size()))
                {
                    if (error) { *error = "TIFF 标签数据偏移无效"; }
                    return false;
                }
                valueData = values.data();
            }

            std::vector<std::uint32_t> decodedValues;
            decodedValues.reserve(entry.count);
            for (std::uint32_t valueIndex = 0; valueIndex < entry.count; ++valueIndex)
            {
                const std::uint8_t* value = valueData + valueIndex * typeSize;
                decodedValues.push_back(entry.type == 3
                                            ? decode16(value, littleEndian)
                                            : decode32(value, littleEndian));
            }

            if (decodedValues.empty())
            {
                continue;
            }
            switch (entry.tag)
            {
            case 256: width = decodedValues[0]; break;
            case 257: height = decodedValues[0]; break;
            case 258: bitsPerSample = static_cast<std::uint16_t>(decodedValues[0]); break;
            case 259: compression = static_cast<std::uint16_t>(decodedValues[0]); break;
            case 262: photometric = static_cast<std::uint16_t>(decodedValues[0]); break;
            case 273: stripOffsets = std::move(decodedValues); break;
            case 274: orientation = static_cast<std::uint16_t>(decodedValues[0]); break;
            case 277: samplesPerPixel = static_cast<std::uint16_t>(decodedValues[0]); break;
            case 278: rowsPerStrip = decodedValues[0]; break;
            case 279: stripByteCounts = std::move(decodedValues); break;
            case 284: planarConfiguration = static_cast<std::uint16_t>(decodedValues[0]); break;
            case 339: sampleFormat = static_cast<std::uint16_t>(decodedValues[0]); break;
            default: break;
            }
        }
        const std::uint32_t nextIfdOffset =
            decode32(rawEntries.data() + static_cast<std::size_t>(entryCount) * 12,
                     littleEndian);
        const bool unsignedInteger = sampleFormat == 1
                                     && (bitsPerSample == 8 || bitsPerSample == 16);
        const bool ieeeFloat = sampleFormat == 3 && bitsPerSample == 32;
        if (width == 0 || height == 0 || (!unsignedInteger && !ieeeFloat)
            || compression != 1 || photometric != 1 || samplesPerPixel != 1
            || planarConfiguration != 1 || orientation != 1
            || rowsPerStrip == 0 || stripOffsets.empty()
            || stripOffsets.size() != stripByteCounts.size())
        {
            if (error)
            {
                *error = "TIFF 仅支持未压缩、单通道、8/16 位无符号或 32 位浮点灰度（MINISBLACK）图像";
            }
            return false;
        }
        if (width > static_cast<std::uint32_t>(std::numeric_limits<int>::max())
            || height > static_cast<std::uint32_t>(std::numeric_limits<int>::max())
            || static_cast<std::uint64_t>(width) * height
                   > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t))
        {
            if (error) { *error = "TIFF 图像尺寸超出支持范围"; }
            return false;
        }
        if (pageCount == 1)
        {
            result.dimensions[0] = static_cast<int>(width);
            result.dimensions[1] = static_cast<int>(height);
        }
        else if (result.dimensions[0] != static_cast<int>(width)
                 || result.dimensions[1] != static_cast<int>(height))
        {
            if (error) { *error = "TIFF 堆栈中的各页尺寸不一致"; }
            return false;
        }
        const std::size_t pageSize = static_cast<std::size_t>(width) * height;
        if (pageSize > std::numeric_limits<std::size_t>::max() - result.voxels.size())
        {
            if (error) { *error = "TIFF 堆栈体素数量溢出"; }
            return false;
        }
        const std::size_t pageStart = result.voxels.size();
        result.voxels.resize(pageStart + pageSize);

        std::size_t rowStart = 0;
        const std::size_t bytesPerPixel = bitsPerSample / 8;
        for (std::size_t strip = 0; strip < stripOffsets.size(); ++strip)
        {
            if (rowStart >= height)
            {
                if (error) { *error = "TIFF 条带数量与图像尺寸不匹配"; }
                return false;
            }
            const std::size_t rows = std::min<std::size_t>(rowsPerStrip, height - rowStart);
            const std::size_t expectedBytes = rows * width * bytesPerPixel;
            if (stripByteCounts[strip] < expectedBytes)
            {
                if (error) { *error = "TIFF 条带数据长度不足"; }
                return false;
            }
            std::vector<std::uint8_t> stripData(expectedBytes);
            if (!readBytes(file, stripOffsets[strip], stripData.data(), stripData.size()))
            {
                if (error) { *error = "TIFF 条带偏移或数据长度无效"; }
                return false;
            }
            for (std::size_t pixel = 0; pixel < rows * width; ++pixel)
            {
                float value = 0.0f;
                if (bitsPerSample == 8)
                {
                    value = static_cast<float>(stripData[pixel]);
                }
                else if (bitsPerSample == 16)
                {
                    value = static_cast<float>(
                        decode16(stripData.data() + pixel * 2, littleEndian));
                }
                else
                {
                    const std::uint32_t bits =
                        decode32(stripData.data() + pixel * 4, littleEndian);
                    static_assert(sizeof(value) == sizeof(bits), "float must be 32-bit");
                    std::memcpy(&value, &bits, sizeof(value));
                    if (!std::isfinite(value))
                    {
                        if (error) { *error = "输入 TIFF 含 NaN 或无穷大浮点值"; }
                        return false;
                    }
                }
                result.voxels[pageStart + rowStart * width + pixel] = value;
            }
            rowStart += rows;
        }
        if (rowStart != height)
        {
            if (error) { *error = "TIFF 条带没有覆盖完整图像"; }
            return false;
        }
        ifdOffset = nextIfdOffset;
    }

    if (pageCount == 0 || pageCount > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        if (error) { *error = "输入 TIFF 不包含有效图像页"; }
        return false;
    }
    result.dimensions[2] = static_cast<int>(pageCount);
    *volume = std::move(result);
    return true;
}

TiffStackWriter::~TiffStackWriter()
{
    if (m_file.is_open())
    {
        m_file.close();
    }
}

bool TiffStackWriter::open(const std::filesystem::path& path, int width, int height,
                           bool floatingPoint, std::string* error)
{
    if (m_file.is_open() || width <= 0 || height <= 0)
    {
        if (error) { *error = "TIFF 输出尺寸无效或写入器已打开"; }
        return false;
    }
    const std::uint64_t pageBytes = static_cast<std::uint64_t>(width)
                                    * static_cast<std::uint64_t>(height) * 4;
    if (pageBytes > kMaxTiffOffset - 8)
    {
        if (error) { *error = "TIFF 单页大小超过经典 TIFF 格式限制"; }
        return false;
    }

    m_file.open(path, std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
    if (!m_file)
    {
        if (error) { *error = "无法创建输出 TIFF: " + path.string(); }
        return false;
    }
    m_path = path;
    m_width = width;
    m_height = height;
    m_floatingPoint = floatingPoint;
    const std::uint8_t header[8] = {'I', 'I', 42, 0, 0, 0, 0, 0};
    m_file.write(reinterpret_cast<const char*>(header), sizeof(header));
    if (!m_file)
    {
        if (error) { *error = "写入 TIFF 文件头失败: " + path.string(); }
        return false;
    }
    return true;
}

bool TiffStackWriter::writeFloatPage(const std::vector<float>& pixels,
                                    const std::string& description,
                                    std::string* error)
{
    if (!m_floatingPoint)
    {
        if (error) { *error = "TIFF 写入器配置为整数像素"; }
        return false;
    }
    const std::size_t expected = static_cast<std::size_t>(m_width) * m_height;
    if (pixels.size() != expected)
    {
        if (error) { *error = "TIFF 投影像素数量与图像尺寸不一致"; }
        return false;
    }
    std::vector<std::uint8_t> bytes;
    bytes.reserve(expected * 4);
    for (float value : pixels)
    {
        std::uint32_t bits = 0;
        static_assert(sizeof(bits) == sizeof(value), "float must be 32-bit");
        std::memcpy(&bits, &value, sizeof(bits));
        append32(&bytes, bits);
    }
    return writePageBytes(bytes.data(), bytes.size(), description, error);
}

bool TiffStackWriter::writeUInt32Page(const std::vector<std::uint32_t>& pixels,
                                     const std::string& description,
                                     std::string* error)
{
    if (m_floatingPoint)
    {
        if (error) { *error = "TIFF 写入器配置为浮点像素"; }
        return false;
    }
    const std::size_t expected = static_cast<std::size_t>(m_width) * m_height;
    if (pixels.size() != expected)
    {
        if (error) { *error = "TIFF 投影像素数量与图像尺寸不一致"; }
        return false;
    }
    std::vector<std::uint8_t> bytes;
    bytes.reserve(expected * 4);
    for (std::uint32_t value : pixels)
    {
        append32(&bytes, value);
    }
    return writePageBytes(bytes.data(), bytes.size(), description, error);
}

bool TiffStackWriter::writePageBytes(const std::uint8_t* bytes, std::size_t byteCount,
                                     const std::string& description, std::string* error)
{
    if (!m_file.is_open() || m_finished || m_width <= 0 || m_height <= 0
        || m_pages.size() >= 100000
        || byteCount != static_cast<std::size_t>(m_width) * m_height * 4)
    {
        if (error) { *error = "TIFF 写入器未打开、已完成或页参数无效"; }
        return false;
    }
    const std::streamoff position = m_file.tellp();
    if (position < 0 || static_cast<std::uint64_t>(position) > kMaxTiffOffset
        || byteCount > kMaxTiffOffset - static_cast<std::uint64_t>(position))
    {
        if (error) { *error = "输出超过经典 TIFF 格式的 4 GiB 偏移限制"; }
        return false;
    }
    m_pages.push_back({static_cast<std::uint32_t>(position), description});
    if (!writeBytes(m_file, bytes, byteCount))
    {
        if (error) { *error = "写入 TIFF 图像数据失败: " + m_path.string(); }
        return false;
    }
    return true;
}

bool TiffStackWriter::finish(std::string* error)
{
    if (!m_file.is_open() || m_finished || m_pages.empty())
    {
        if (error) { *error = "TIFF 写入器没有可完成的图像页"; }
        return false;
    }
    const std::streamoff directoryStart = m_file.tellp();
    constexpr std::uint16_t entryCount = 11;
    constexpr std::uint32_t directorySize = 2 + entryCount * 12 + 4;
    if (directoryStart < 0
        || static_cast<std::uint64_t>(directoryStart)
               + static_cast<std::uint64_t>(directorySize) * m_pages.size()
               > kMaxTiffOffset)
    {
        if (error) { *error = "输出超过经典 TIFF 格式的 4 GiB 偏移限制"; }
        return false;
    }

    std::uint64_t descriptionStart =
        static_cast<std::uint64_t>(directoryStart)
        + static_cast<std::uint64_t>(directorySize) * m_pages.size();
    std::vector<std::uint32_t> descriptionOffsets;
    descriptionOffsets.reserve(m_pages.size());
    for (const PageInfo& page : m_pages)
    {
        if (page.description.size() + 1 > kMaxTiffOffset - descriptionStart)
        {
            if (error) { *error = "TIFF 页描述信息偏移溢出"; }
            return false;
        }
        descriptionOffsets.push_back(static_cast<std::uint32_t>(descriptionStart));
        descriptionStart += page.description.size() + 1;
    }

    const std::uint16_t bitsPerSample = 32;
    const std::uint16_t sampleFormat = m_floatingPoint ? 3 : 1;
    const std::uint32_t pageByteCount =
        static_cast<std::uint32_t>(static_cast<std::uint64_t>(m_width) * m_height * 4);
    for (std::size_t pageIndex = 0; pageIndex < m_pages.size(); ++pageIndex)
    {
        std::vector<std::uint8_t> ifd;
        ifd.reserve(directorySize);
        append16(&ifd, entryCount);
        auto addShort = [&ifd](std::uint16_t tag, std::uint16_t value) {
            append16(&ifd, tag);
            append16(&ifd, 3);
            append32(&ifd, 1);
            append16(&ifd, value);
            append16(&ifd, 0);
        };
        auto addLong = [&ifd](std::uint16_t tag, std::uint32_t value) {
            append16(&ifd, tag);
            append16(&ifd, 4);
            append32(&ifd, 1);
            append32(&ifd, value);
        };
        addLong(256, static_cast<std::uint32_t>(m_width));
        addLong(257, static_cast<std::uint32_t>(m_height));
        addShort(258, bitsPerSample);
        addShort(259, 1);
        addShort(262, 1);
        append16(&ifd, 270);
        append16(&ifd, 2);
        append32(&ifd, static_cast<std::uint32_t>(m_pages[pageIndex].description.size() + 1));
        append32(&ifd, descriptionOffsets[pageIndex]);
        addLong(273, m_pages[pageIndex].pixelOffset);
        addShort(277, 1);
        addLong(278, static_cast<std::uint32_t>(m_height));
        addLong(279, pageByteCount);
        addShort(339, sampleFormat);
        const std::uint64_t nextOffset =
            pageIndex + 1 < m_pages.size()
                ? static_cast<std::uint64_t>(directoryStart)
                      + static_cast<std::uint64_t>(directorySize) * (pageIndex + 1)
                : 0;
        append32(&ifd, static_cast<std::uint32_t>(nextOffset));
        if (!writeBytes(m_file, ifd.data(), ifd.size()))
        {
            if (error) { *error = "写入 TIFF 图像目录失败: " + m_path.string(); }
            return false;
        }
    }
    for (const PageInfo& page : m_pages)
    {
        m_file.write(page.description.c_str(),
                     static_cast<std::streamsize>(page.description.size() + 1));
    }
    if (!m_file)
    {
        if (error) { *error = "写入 TIFF 页描述失败: " + m_path.string(); }
        return false;
    }

    m_file.seekp(4, std::ios::beg);
    std::vector<std::uint8_t> firstIfd;
    append32(&firstIfd, static_cast<std::uint32_t>(directoryStart));
    if (!writeBytes(m_file, firstIfd.data(), firstIfd.size()))
    {
        if (error) { *error = "更新 TIFF 图像目录偏移失败: " + m_path.string(); }
        return false;
    }
    m_file.flush();
    if (!m_file)
    {
        if (error) { *error = "刷新 TIFF 输出失败: " + m_path.string(); }
        return false;
    }
    m_finished = true;
    m_file.close();
    return true;
}

} // namespace precisioncbct::simulation
