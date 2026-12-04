# XraySimulation

Standalone CPU spectral cone-beam simulation. The executable reads a TIFF volume and `config.xml`, simulates each configured view, and writes multipage TIFF stacks for transmission, effective attenuation, line integral, and photon counts.

## Build and run

```powershell
cmake -S .\XraySimulation -B .\XraySimulation\build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build .\XraySimulation\build --parallel
.\XraySimulation\build\XraySimulation.exe
```

Run these commands from the repository root with MinGW installed. The executable takes no command-line arguments and automatically reads `config.xml` beside itself. CMake copies the configuration into the build directory after compilation. Paths in the XML are resolved relative to the XML file. Set `Volume.file` to your input TIFF before running.

## Input TIFF

Input must be classic TIFF with uncompressed, single-channel, unsigned 8-bit or 16-bit grayscale pages, or 32-bit IEEE floating-point grayscale pages, using MINISBLACK photometric interpretation and top-left orientation. A multipage TIFF is interpreted as an x-fastest, y-next, z-last voxel stack. `Volume.center="true"` places the volume center at the imaging isocenter; otherwise set all three origin attributes. Spacing and origin are in millimeters. Classic TIFF's 4 GiB offset limit applies to each input and output file.

With no `<Materials>` block, all nonzero input voxels are treated as the material configured by `Physics.material`. For labeled input, provide one `<Material value="..." name="..."/>` per material under `<Materials>`; zero remains air, and each listed TIFF sample value maps to a material label. Material names are `Water`, `CorticalBone`, `PMMA`, `Air`, and `Aluminum`.

## Configuration and outputs

`Geometry` configures SAD, SDD, detector sampling, the initial angle, angular step, and view count. `Spectrum`, `Noise`, and `Detector` configure spectrum generation, Poisson sampling, scatter, PSF, pixel crosstalk, and electronic noise. `Output.base` supplies a filename stem; the program appends `_transmission`, `_effective_mu`, `_line_integral`, and `_photon_counts`. Each output is an uncompressed multipage 32-bit TIFF, with one page per view and the angle stored in the page description.
