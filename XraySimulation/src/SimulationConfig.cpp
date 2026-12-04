#include "SimulationConfig.h"
#include "AttenuationTable.h"

#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace precisioncbct::simulation {
namespace {

struct XmlNode
{
    std::string name;
    std::map<std::string, std::string> attributes;
    std::vector<XmlNode> children;
};

class XmlParser
{
public:
    explicit XmlParser(std::string text) : m_text(std::move(text)) {}

    XmlNode parse()
    {
        skipMisc();
        XmlNode root = parseElement();
        skipMisc();
        if (m_position != m_text.size())
        {
            fail("XML 根元素之后存在多余内容");
        }
        return root;
    }

private:
    [[noreturn]] void fail(const std::string& message) const
    {
        throw std::runtime_error(message + "（偏移 " + std::to_string(m_position) + "）");
    }

    bool startsWith(const char* text) const
    {
        return m_text.compare(m_position, std::char_traits<char>::length(text), text) == 0;
    }

    void skipWhitespace()
    {
        while (m_position < m_text.size()
               && std::isspace(static_cast<unsigned char>(m_text[m_position])))
        {
            ++m_position;
        }
    }

    void skipMisc()
    {
        while (true)
        {
            skipWhitespace();
            if (startsWith("<?"))
            {
                const std::size_t end = m_text.find("?>", m_position + 2);
                if (end == std::string::npos) { fail("XML 声明未闭合"); }
                m_position = end + 2;
            }
            else if (startsWith("<!--"))
            {
                const std::size_t end = m_text.find("-->", m_position + 4);
                if (end == std::string::npos) { fail("XML 注释未闭合"); }
                m_position = end + 3;
            }
            else
            {
                break;
            }
        }
    }

    std::string parseName()
    {
        const std::size_t start = m_position;
        while (m_position < m_text.size())
        {
            const char ch = m_text[m_position];
            if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '_' || ch == '-'
                  || ch == ':' || ch == '.'))
            {
                break;
            }
            ++m_position;
        }
        if (start == m_position) { fail("XML 名称缺失"); }
        return m_text.substr(start, m_position - start);
    }

    std::string decodeEntities(std::string value)
    {
        const std::pair<const char*, const char*> entities[] = {
            {"&amp;", "&"}, {"&lt;", "<"}, {"&gt;", ">"}, {"&quot;", "\""},
            {"&apos;", "'"}};
        for (const auto& entity : entities)
        {
            std::size_t position = 0;
            while ((position = value.find(entity.first, position)) != std::string::npos)
            {
                value.replace(position, std::char_traits<char>::length(entity.first), entity.second);
                position += std::char_traits<char>::length(entity.second);
            }
        }
        if (value.find('&') != std::string::npos)
        {
            fail("XML 属性含不支持或未闭合的实体");
        }
        return value;
    }

    XmlNode parseElement()
    {
        if (m_position >= m_text.size() || m_text[m_position] != '<' || startsWith("</"))
        {
            fail("预期 XML 开始标签");
        }
        ++m_position;
        XmlNode node;
        node.name = parseName();

        while (true)
        {
            skipWhitespace();
            if (startsWith("/>"))
            {
                m_position += 2;
                return node;
            }
            if (m_position < m_text.size() && m_text[m_position] == '>')
            {
                ++m_position;
                break;
            }

            const std::string key = parseName();
            skipWhitespace();
            if (m_position >= m_text.size() || m_text[m_position] != '=')
            {
                fail("XML 属性缺少等号");
            }
            ++m_position;
            skipWhitespace();
            if (m_position >= m_text.size()
                || (m_text[m_position] != '"' && m_text[m_position] != '\''))
            {
                fail("XML 属性值必须使用引号");
            }
            const char quote = m_text[m_position++];
            const std::size_t valueStart = m_position;
            const std::size_t valueEnd = m_text.find(quote, valueStart);
            if (valueEnd == std::string::npos) { fail("XML 属性值未闭合"); }
            std::string value = decodeEntities(m_text.substr(valueStart, valueEnd - valueStart));
            if (!node.attributes.emplace(key, std::move(value)).second)
            {
                fail("XML 属性重复: " + key);
            }
            m_position = valueEnd + 1;
        }

        while (true)
        {
            skipWhitespace();
            if (startsWith("</"))
            {
                m_position += 2;
                const std::string closeName = parseName();
                skipWhitespace();
                if (closeName != node.name || m_position >= m_text.size()
                    || m_text[m_position] != '>')
                {
                    fail("XML 结束标签与开始标签不匹配");
                }
                ++m_position;
                return node;
            }
            if (startsWith("<!--"))
            {
                skipMisc();
                continue;
            }
            if (m_position < m_text.size() && m_text[m_position] == '<')
            {
                node.children.push_back(parseElement());
                continue;
            }
            if (m_position >= m_text.size())
            {
                fail("XML 元素未闭合: " + node.name);
            }
            if (!std::isspace(static_cast<unsigned char>(m_text[m_position])))
            {
                fail("配置 XML 不支持文本节点");
            }
        }
    }

    std::string m_text;
    std::size_t m_position = 0;
};

const XmlNode* findChild(const XmlNode& parent, const std::string& name)
{
    const XmlNode* result = nullptr;
    for (const XmlNode& child : parent.children)
    {
        if (child.name == name)
        {
            if (result != nullptr)
            {
                throw std::runtime_error("XML 元素重复: " + name);
            }
            result = &child;
        }
    }
    return result;
}

std::string requiredAttribute(const XmlNode& node, const std::string& name)
{
    const auto it = node.attributes.find(name);
    if (it == node.attributes.end() || it->second.empty())
    {
        throw std::runtime_error("元素 <" + node.name + "> 缺少属性 " + name);
    }
    return it->second;
}

std::string attribute(const XmlNode& node, const std::string& name,
                      const std::string& defaultValue)
{
    const auto it = node.attributes.find(name);
    return it == node.attributes.end() ? defaultValue : it->second;
}

double parseDouble(const std::string& value, const std::string& name)
{
    std::size_t parsed = 0;
    double result = 0.0;
    try
    {
        result = std::stod(value, &parsed);
    }
    catch (const std::exception&)
    {
        throw std::runtime_error("数值属性非法: " + name + "=" + value);
    }
    if (parsed != value.size() || !std::isfinite(result))
    {
        throw std::runtime_error("数值属性非法: " + name + "=" + value);
    }
    return result;
}

int parseInt(const std::string& value, const std::string& name)
{
    std::size_t parsed = 0;
    long long result = 0;
    try
    {
        result = std::stoll(value, &parsed);
    }
    catch (const std::exception&)
    {
        throw std::runtime_error("整数属性非法: " + name + "=" + value);
    }
    if (parsed != value.size() || result < std::numeric_limits<int>::min()
        || result > std::numeric_limits<int>::max())
    {
        throw std::runtime_error("整数属性非法: " + name + "=" + value);
    }
    return static_cast<int>(result);
}

bool parseBool(const std::string& value, const std::string& name)
{
    if (value == "true" || value == "1") { return true; }
    if (value == "false" || value == "0") { return false; }
    throw std::runtime_error("布尔属性非法（使用 true/false）: " + name);
}

void readIntAttribute(const XmlNode& node, const char* name, int* value)
{
    const auto it = node.attributes.find(name);
    if (it != node.attributes.end())
    {
        *value = parseInt(it->second, name);
    }
}

std::filesystem::path resolvePath(const std::filesystem::path& configPath,
                                  const std::string& fileName)
{
    std::filesystem::path filePath(fileName);
    if (filePath.is_relative())
    {
        filePath = configPath.parent_path() / filePath;
    }
    return filePath.lexically_normal();
}

} // namespace

bool loadSimulationConfig(const std::filesystem::path& path,
                          SimulationConfig* config,
                          std::string* error)
{
    if (config == nullptr)
    {
        if (error) { *error = "配置输出对象为空"; }
        return false;
    }
    try
    {
        std::ifstream input(path, std::ios::binary);
        if (!input)
        {
            throw std::runtime_error("无法打开 XML 配置: " + path.string());
        }
        std::ostringstream contents;
        contents << input.rdbuf();
        if (!input.good() && !input.eof())
        {
            throw std::runtime_error("读取 XML 配置失败: " + path.string());
        }

        const XmlNode root = XmlParser(contents.str()).parse();
        if (root.name != "XraySimulation")
        {
            throw std::runtime_error("XML 根元素必须为 <XraySimulation>");
        }

        SimulationConfig result;
        const XmlNode* volume = findChild(root, "Volume");
        const XmlNode* geometry = findChild(root, "Geometry");
        const XmlNode* spectrum = findChild(root, "Spectrum");
        const XmlNode* physics = findChild(root, "Physics");
        const XmlNode* noise = findChild(root, "Noise");
        const XmlNode* detector = findChild(root, "Detector");
        const XmlNode* output = findChild(root, "Output");
        const XmlNode* materials = findChild(root, "Materials");
        if (!volume || !geometry || !spectrum || !physics || !noise || !detector || !output)
        {
            throw std::runtime_error(
                "配置必须包含 Volume、Geometry、Spectrum、Physics、Noise、Detector、Output");
        }

        result.volumeFile = resolvePath(path, requiredAttribute(*volume, "file"));
        result.spacingMm = {
            parseDouble(attribute(*volume, "spacingXmm", "1"), "spacingXmm"),
            parseDouble(attribute(*volume, "spacingYmm", "1"), "spacingYmm"),
            parseDouble(attribute(*volume, "spacingZmm", "1"), "spacingZmm")};
        result.centerVolume = parseBool(attribute(*volume, "center", "true"), "center");
        const char* originNames[] = {"originXmm", "originYmm", "originZmm"};
        bool anyOrigin = false;
        bool allOrigins = true;
        for (int axis = 0; axis < 3; ++axis)
        {
            const auto it = volume->attributes.find(originNames[axis]);
            anyOrigin = anyOrigin || it != volume->attributes.end();
            allOrigins = allOrigins && it != volume->attributes.end();
            if (it != volume->attributes.end())
            {
                result.originMm[axis] = parseDouble(it->second, originNames[axis]);
            }
        }
        if (anyOrigin && !allOrigins)
        {
            throw std::runtime_error("Volume 的 originXmm、originYmm、originZmm 必须同时设置");
        }
        if (allOrigins)
        {
            result.centerVolume = false;
        }
        for (double spacing : result.spacingMm)
        {
            if (spacing <= 0.0)
            {
                throw std::runtime_error("Volume spacing 必须大于 0");
            }
        }

        result.geometry.sourceAxisDistanceMm =
            parseDouble(attribute(*geometry, "sourceAxisDistanceMm", "500"),
                        "sourceAxisDistanceMm");
        result.geometry.sourceDetectorDistanceMm =
            parseDouble(attribute(*geometry, "sourceDetectorDistanceMm", "1000"),
                        "sourceDetectorDistanceMm");
        result.geometry.pixelSizeMm =
            parseDouble(attribute(*geometry, "pixelSizeMm", "0.4"), "pixelSizeMm");
        readIntAttribute(*geometry, "columns", &result.geometry.columns);
        readIntAttribute(*geometry, "rows", &result.geometry.rows);
        result.startAngleDeg =
            parseDouble(attribute(*geometry, "startAngleDeg", "0"), "startAngleDeg");
        result.angleStepDeg =
            parseDouble(attribute(*geometry, "angleStepDeg", "1"), "angleStepDeg");
        readIntAttribute(*geometry, "viewCount", &result.viewCount);
        if (!result.geometry.isValid() || result.angleStepDeg == 0.0
            || result.viewCount <= 0 || result.viewCount > 100000)
        {
            throw std::runtime_error("投影几何、角度步长或视角数量非法");
        }

        result.spectrum.tubeVoltageKvp =
            parseDouble(attribute(*spectrum, "tubeVoltageKvp", "100"), "tubeVoltageKvp");
        result.spectrum.inherentFiltrationAlMm =
            parseDouble(attribute(*spectrum, "inherentFiltrationAlMm", "2.5"),
                        "inherentFiltrationAlMm");
        result.spectrum.binWidthKeV =
            parseDouble(attribute(*spectrum, "binWidthKeV", "1"), "binWidthKeV");
        if (result.spectrum.tubeVoltageKvp <= 10.0 || result.spectrum.binWidthKeV <= 0.0
            || result.spectrum.inherentFiltrationAlMm < 0.0)
        {
            throw std::runtime_error("能谱参数非法");
        }

        if (!parseMaterial(requiredAttribute(*physics, "material"), &result.material))
        {
            throw std::runtime_error("不支持的材料: " + physics->attributes.at("material"));
        }
        if (materials != nullptr)
        {
            for (const XmlNode& materialNode : materials->children)
            {
                if (materialNode.name != "Material")
                {
                    throw std::runtime_error("<Materials> 仅允许包含 <Material>");
                }
                const int intensityValue =
                    parseInt(requiredAttribute(materialNode, "value"), "value");
                if (intensityValue < 1 || intensityValue > 65535)
                {
                    throw std::runtime_error("材料体素 value 必须在 1..65535 范围内");
                }
                Material mappedMaterial;
                const std::string materialName = requiredAttribute(materialNode, "name");
                if (!parseMaterial(materialName, &mappedMaterial))
                {
                    throw std::runtime_error("不支持的材料: " + materialName);
                }
                for (const InputMaterial& existing : result.inputMaterials)
                {
                    if (existing.intensityValue == intensityValue)
                    {
                        throw std::runtime_error("材料体素 value 重复: "
                                                 + std::to_string(intensityValue));
                    }
                }
                result.inputMaterials.push_back(
                    {static_cast<std::uint16_t>(intensityValue), mappedMaterial});
            }
            if (result.inputMaterials.empty())
            {
                throw std::runtime_error("<Materials> 至少需要一个 <Material>");
            }
            if (result.inputMaterials.size() > kMaxTrackedMaterials)
            {
                throw std::runtime_error("最多支持 4 种材料");
            }
        }

        result.incidentPhotonsPerPixel =
            parseDouble(attribute(*noise, "incidentPhotonsPerPixel", "100000"),
                        "incidentPhotonsPerPixel");
        result.enableNoise = parseBool(attribute(*noise, "poisson", "true"), "poisson");
        const int seed = parseInt(attribute(*noise, "seed", "20261026"), "seed");
        if (result.incidentPhotonsPerPixel <= 0.0 || seed < 0)
        {
            throw std::runtime_error("入射光子数必须大于 0，随机种子不能为负");
        }
        result.seed = static_cast<std::uint32_t>(seed);

        result.detector.scatterToPrimaryRatio =
            parseDouble(attribute(*detector, "scatterToPrimaryRatio", "0"),
                        "scatterToPrimaryRatio");
        result.detector.scatterBlurSigmaPixels =
            parseDouble(attribute(*detector, "scatterBlurSigmaPixels", "20"),
                        "scatterBlurSigmaPixels");
        result.detector.detectorBlurSigmaPixels =
            parseDouble(attribute(*detector, "psfSigmaPixels", "0"), "psfSigmaPixels");
        result.detector.crosstalkFraction =
            parseDouble(attribute(*detector, "crosstalkFraction", "0"),
                        "crosstalkFraction");
        result.detector.electronicNoisePhotons =
            parseDouble(attribute(*detector, "electronicNoisePhotons", "0"),
                        "electronicNoisePhotons");
        if (result.detector.scatterToPrimaryRatio < 0.0
            || result.detector.scatterBlurSigmaPixels < 0.0
            || result.detector.detectorBlurSigmaPixels < 0.0
            || result.detector.crosstalkFraction < 0.0
            || result.detector.crosstalkFraction >= 0.5
            || result.detector.electronicNoisePhotons < 0.0)
        {
            throw std::runtime_error("探测器/散射参数超出有效范围");
        }

        result.outputBase = resolvePath(path, requiredAttribute(*output, "base"));
        *config = std::move(result);
        return true;
    }
    catch (const std::exception& exception)
    {
        if (error) { *error = exception.what(); }
        return false;
    }
}

} // namespace precisioncbct::simulation
