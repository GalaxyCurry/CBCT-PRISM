cmake_minimum_required(VERSION 3.16)
project(XraySimulation LANGUAGES CXX)

find_package(Threads REQUIRED)

add_executable(XraySimulation
    src/AttenuationTable.cpp
    src/ConeBeamView.cpp
    src/CpuProjector.cpp
    src/DetectorModel.cpp
    src/MonoenergeticProjector.cpp
    src/SimulationConfig.cpp
    src/SpectralProjector.cpp
    src/TiffStack.cpp
    src/XraySpectrum.cpp
    src/main.cpp
)


target_compile_definitions(XraySimulation PRIVATE
    XRAY_CONFIG_PATH="${CMAKE_CURRENT_SOURCE_DIR}/config.xml")

target_compile_features(XraySimulation PRIVATE cxx_std_17)
target_include_directories(XraySimulation PRIVATE include)
target_link_libraries(XraySimulation PRIVATE Threads::Threads)

if(MSVC)
    target_compile_options(XraySimulation PRIVATE /W4 /permissive-)
else()
    target_compile_options(XraySimulation PRIVATE -Wall -Wextra -Wpedantic)
endif()
