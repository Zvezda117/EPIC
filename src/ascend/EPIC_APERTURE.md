# EPIC aperture and native FFT conventions

The offline command accepts complex, already calibrated and zenith-tracked voltages in ENU order. Select `--aperture epic` to reproduce the legacy aperture's spatial weighting, or add `--fft asdsip` to execute native complex transforms on an Ascend NPU. For example, given a prepared input:

```bash
source ~/Ascend/ascend-toolkit/set_env.sh
source ~/Ascend/nnal/asdsip/set_env.sh
# This deployment has Python 3.12.9 and the driver in separate library directories.
export LD_LIBRARY_PATH="/opt/buildtools/python-3.12.9/lib:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH}"
python src/ascend/dual_imager.py --device npu:1 --input ghana.npz \
  --aperture epic --fft asdsip --remove-auto --size 64 --spacing 0.5 \
  --support 2 --oversample 2 --effective-area 25 --time-block 8
```

## Physical sampling and aperture

- The grid uses east on columns and north on rows, the centre of the ENU bounding box, and the observing RF to convert metres to wavelengths. For an upstream grid resolution `r` in degrees and image width `N`, use aperture spacing `1 / (2 N sin(πr/360))` wavelengths. Centred sky pixels have direction cosines `(kx,ky)/(N spacing)`. The disk satisfying `l² + m² ≤ 1` is the visible hemisphere. MOFF projects into the horizontal aperture plane. Exact FX also uses the up coordinate.
- The first channel of an upstream shard sets the minimum GCF texture dimension to `ceil(sqrt(0.1313) × wavelength_m × 10)`, combined with the effective-area setting `int(10 sqrt(aeff_m2))`. The default 25 m² is the upstream first-shard setting. Independent acquisitions can choose their own value. A mixed-station experiment requires its own illumination model.
- The implementation follows the separable prolate spheroidal texture, zero outer border, clamped linear CUDA texel coordinates, 5×5 midpoint quadrature, integer decimetres per grid cell, truncation toward zero for grid indices, and per-antenna normalization over the valid footprint. The integer conversion in the upstream `GcfPixelIntegral` means that a cell narrower than 0.1 m samples the texture origin throughout each support cell. This choice can materially affect high-frequency results. A partially clipped footprint is normalized over illuminated grid cells, following the upstream kernel. The offline path raises an error when any input antenna has no illuminated grid cell. Increase grid extent or explicitly select a different subarray before comparing against FX.
- The correction uses the repository's own `src/python/imaging_math.py::correction_grid`. As in the legacy host code, the finer correction stencil keeps original antenna coordinates and boundary grid and divides physical spacing by the oversampling factor. The per-channel relative power floor is `1e-6`. The offline output centres the correction and normalizes its DC value to one. Matched FX receives the same correction. Exact-steering FX has a different spatial response.
- Each pixel's four coherencies are `XX, YY, Re(XY*), Im(XY*)`, with `XY*` denoting X times conjugate Y. Auto removal subtracts each calibrated antenna's own four products weighted by the squared field response of its footprint before spatial power correction. The caller supplies calibrated voltages and may supply a zero-valued channel/polarization for unavailable measurements.
- For the same calibrated samples and gains, the legacy kernel sums T time samples and returns an unshifted transposed image. Convert offline power `I[y,x,p]` back to that buffer with `ifftshift(I, axes=(0,1)).transpose(1,0,2) × T × N/64² × (N × oversample)⁴`. The last factor restores the absolute upstream gridding correction. This relationship applies before downstream accumulation or FITS transformations. Floating-point gridding and the CUDA kernel's half-precision rounding affect hardware comparisons.

The aperture code follows `src/ex/py_funcs.hpp`, `src/ex/cu_helpers.cuh`, `src/ex/MOFF_correlator.hpp`, `src/ex/gridder.cuh` and `src/ex/fft_dx.cuh`. It assumes an offline fixed-frequency block and readied input gains. The packet receiver, calibration, channel sharding, CUDA half FFT arithmetic, channel reducer and FITS writer remain outside this module's scope.

## Reproducible checks

```bash
python tests/test_ascend_cuda_oracle.py
python tests/test_ascend_aperture.py
EPIC_ASDSIP_TEST_DEVICE=npu:1 python tests/test_ascend_aperture.py
python experiments/ascend/benchmark_fft.py ghana.npz --device npu:1
```

The first test compiles the unchanged direct DFT reference function from the upstream GPU regression with CPU-only input structures. For 16 antennas at 159.375 MHz, a 64² grid, support 3, oversampling 2, nontrivial complex gains and two dual-pol samples, maximum per-product peak-scaled errors against this reference were 2.52e−12 including self terms and 3.41e−12 after subtracting them. The test supplies the same footprints to both paths. Separate tests check the 25-point texture quadrature against a scalar 2-D implementation, the constant-one texture fixture used by the CUDA GCF regression, and off-axis response and self products. Direct comparison with a NVIDIA device needs a separately acquired CUDA execution on matched data.

The ASDSIP 9.1.0 adapter packs real/imaginary FP32 arrays at the complex64 ABI, uses the active torch_npu stream, and calls the native 2-D C2C inverse. It synchronizes the producer queue before external dispatch and the FFT before releasing the plan, descriptors and workspace. Device 1 on `Ascend910_9362` executed batch-two transforms of 16², 64² and 128² with peak-scaled errors of 1.10e−7, 1.79e−7 and 3.27e−7 against NumPy. The native inverse is unnormalized.

The single-process TART Ghana timing in `experiments/ascend/results/tart-epic-fft-ablation.json` alternates both backends on eight identical frames, 24 antennas, 64², first polarization populated, self terms removed. After five warmups per method, twenty paired calls measured 3.223 ms median for the butterfly and 2.477 ms for ASDSIP (1.30×). The full device-resident MOFF measurement includes gridding, transform, products, self subtraction and correction, as well as the native adapter's plan, workspace and synchronization. Input transfer and geometry preparation precede timing. The peak-scaled difference between the two images was 3.50e−6. These timings describe the tested workload and shared-node conditions.

## Gridding only occupied aperture cells

The optional `--compact-grid` mode selects nonzero rows of the channel footprint once. It gathers voltages in the original within-row order, reduces all weights for each occupied cell, and writes those values to distinct rows of a zero-initialized full grid. The FFT, self power, gain convention, image shape and gridding correction are shared with dense gridding. The mode works with either supported aperture and FFT. The transfer and setup for the compact indices occur before processing the channel's first time block.

```bash
python src/ascend/dual_imager.py --input ghana.npz --device npu:1 --aperture epic \
  --fft asdsip --compact-grid --remove-auto --size 64 --time-block 8
python experiments/ascend/benchmark_compact_grid.py ghana.npz aavs2_small.npz \
  --device npu:1 --output compact-timing.json
python experiments/ascend/profile_device.py ghana.npz --device npu:1 \
  --compare-compact-grid --output compact-cann.json
python tests/test_ascend_compact_grid.py
```

On all 24 TART antennas, 96 of 4096 cells were occupied. Compact gridding reduced median device-resident MOFF time from 2.474 to 1.266 ms at eight snapshots, and from 13.003 to 1.602 ms at 64. On all 256 AAVS2 antennas, 938 cells were occupied; corresponding times were 2.670 to 1.657 ms and 4.761 to 2.383 ms. Each shape had five warmups per implementation followed by 20 alternating timing pairs. The four products agreed exactly between implementations on these inputs. See `experiments/ascend/results/full-array-compact-grid-npu1.json` for the raw timings and independent FP64 errors.

A separate CANN acquisition at TART T=8 measured two `GatherV3` tasks taking 1460.512 µs together with dense rows and 17.740 µs with compact rows. Writing the complete aperture introduced two `ScatterUpdate` tasks totalling 22.420 µs and two `ZerosLike` tasks totalling 15.499 µs. As the device task count changed from 80 to 90, summed task duration fell from 1995.239 to 658.387 µs. The detailed task groups are in `experiments/ascend/results/tart-compact-grid-cann-npu1.json`.
