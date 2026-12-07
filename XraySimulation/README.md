# XraySimulation

Standalone CPU spectral cone-beam simulation. The executable reads a TIFF volume and `config.xml`, simulates each configured view, and writes multipage TIFF stacks for transmission, effective attenuation, line integral, and photon counts.

## Build and run

```powershell
cmake -S .\XraySimulation -B .\XraySimulation\build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build .\XraySimulation\build --parallel
.\XraySimulation\build\XraySimulation.exe
```

Run these commands from the repository root with MinGW installed. The executable takes no command-line arguments and automatically reads `config.xml` beside itself. CMake copies the configuration into the build directory after compilation. Paths in the XML are resolved relative to the XML file. Set the `<Volume><file>` value to your input TIFF before running (surrounding quotes are tolerated).

## Input TIFF

Input must be classic TIFF with uncompressed, single-channel, unsigned 8-bit or 16-bit grayscale pages, or 32-bit IEEE floating-point grayscale pages, using MINISBLACK photometric interpretation and top-left orientation. A multipage TIFF is interpreted as an x-fastest, y-next, z-last voxel stack. `<Volume><center>true</center>` places the volume center at the imaging isocenter; otherwise set all three `<originXmm>`, `<originYmm>`, `<originZmm>` elements. Spacing and origin are in millimeters. Classic TIFF's 4 GiB offset limit applies to each input and output file.

With no `<Materials>` block, all nonzero input voxels are treated as the material configured by `<Physics><material>`. For labeled input, provide one `<Material><value>..</value><name>..</name></Material>` per material under `<Materials>` (the legacy `value="..." name="..."` attributes are still accepted); zero remains air, and each listed TIFF sample value maps to a material label. Material names are `Water`, `CorticalBone`, `PMMA`, `Air`, and `Aluminum`.

## Configuration and outputs

`Geometry` configures SAD, SDD, detector sampling, the initial angle, angular step, and view count. `Spectrum`, `Noise`, and `Detector` configure spectrum generation, Poisson sampling, scatter, PSF, pixel crosstalk, and electronic noise. Every parameter is a child element of its section (for example `<Geometry><sourceAxisDistanceMm>500</sourceAxisDistanceMm>...</Geometry>`); the old attribute syntax is still accepted as a fallback. `<Physics><mode>` selects the projector: `spectral` (default, multi-energy weighted, supports beam hardening and `<Materials>`) or `monoenergetic` (single-μ baseline). `<monoEnergyKeV>` (10–1000 keV) is required when `mode` is `monoenergetic` and sets the energy used to look up the attenuation coefficient. `<Detector><enabled>` (default `true`) is the explicit switch for the detector chain: when `false`, scatter/PSF/crosstalk/electronic noise are all skipped and only `<Noise><poisson>` applies; this holds for both `spectral` and `monoenergetic` modes. `<Output><base>` supplies a filename stem; the program appends `_transmission`, `_effective_mu`, `_line_integral`, and `_photon_counts`. Each output is an uncompressed multipage 32-bit TIFF, with one page per view and the angle stored in the page description.
