# Reproduce the AAVS2 external comparisons

The AAVS2 team released a snapshot of 256 dual-linear antennas, the independently channelised and correlated UVFITS from that snapshot, a receiver coordinate table, and a MIRIAD self-calibration solution. All four files have fixed Zenodo MD5 digests embedded in the preparation code. The scripts need NumPy, h5py and Astropy. The optional solar search also needs SciPy; the figure needs Matplotlib. The host checks used NumPy 1.26.4, h5py 3.13.0, Astropy 7.0.2 and SciPy 1.15.3. Select the HDF5, UVFITS and station-coordinate files used by these commands, plus the MIRIAD ZIP for the solar test, when downloading manually. [Zenodo record v2](https://zenodo.org/records/10039078)

Run these commands from the repository root. Set `D` to a writable directory. On an Ascend host the device commands use the PyTorch NPU environment for this repository. The comparison commands run on the host.

```bash
D=/tmp/epic-public/aavs2
E=experiments/ascend
python "$E/prepare_aavs2.py" --download --data-dir "$D" --output "$D/aavs2_full.npz"
python "$E/prepare_aavs2.py" --data-dir "$D" --frames 64 --output "$D/aavs2_small.npz"
python "$E/prepare_aavs2.py" --data-dir "$D" --reference-flags --output "$D/aavs2_flagged_full.npz"
python "$E/compare_aavs2.py" --data-dir "$D" --input "$D/aavs2_full.npz" --check-spectrum --output "$D/public-cpu.json"

python src/ascend/dual_imager.py --device npu:0 --backend both --input "$D/aavs2_flagged_full.npz" --output "$D/npu-flags.npz" --size 64 --spacing 0.5 --time-block 32 --fft asdsip --aperture bilinear --remove-auto --save-vis
python "$E/compare_aavs2.py" --data-dir "$D" --input "$D/aavs2_flagged_full.npz" --npu "$D/npu-flags.npz" --output "$D/public-images.json"
```

The observed coarse channel is 204 at 159.375 MHz. Consecutive pairs of packed signed complex bytes represent real and imaginary parts. Each antenna contributes X followed by Y. Preparation selects the zero-offset bin of each non-overlapping 32-point forward FFT and divides by √32. The official observing script requests 4,096 spectra per integration. The correlator tests its stop condition after each group of 25 spectra. The first 4,100 spectra, or 131,200 samples and 0.141696 s, reproduce the sole published UVFITS integration. The remaining data cannot complete another batch of 4,100. A 64-spectrum cut is useful for backend agreement and does not span the published integration. [Station conversion script](https://github.com/ska-sci-ops/aavs-calibration/blob/d2da2453087dda8ddaeb27cea0c4319b044580b9/volt2uv.sh) · [Correlator implementation](https://github.com/MWATelescope/corr_GPU/blob/6f0beba805c49987fc36431cfe7d3524fe9470ff/corr_gpu_complex.cu)

The first HDF5 sample is at 04:47:39.852110 UTC on 2022-11-30. The UVFITS timestamp is 04:47:39.070 UTC. The station conversion script truncates the sample timestamp to an integer second. The UVFITS value agrees with that second plus half the nominal 0.14 s. Its declared 24.41406 kHz spacing comes from 0.78125 MHz divided by 32. The physical FFT spacing from 1.08 μs samples is 28.935185 kHz. Both axes meet at the center bin. The optional spectrum check exercises 32 bins on 91 designated XX baselines and reproduces the frequency labels actually used to generate the UVFITS fringe phase. [UVFITS header generation](https://github.com/ska-sci-ops/aavs-calibration/blob/d2da2453087dda8ddaeb27cea0c4319b044580b9/Lfile2uvfits_eda.sh)

For the baseline test the fixed conversion is `V_fits(i,j) = mean(e_i conj(e_j)) exp(-2π i ν WW_ij)`, with WW in seconds. Select positive weights separately per baseline and polarization. This leaves 244 X feeds, 231 Y feeds and 229 feeds in common. The UVFITS writer omits all YX self-pairs and stores their conjugate counterparts in XY. For the image test, zero flagged feeds in the device input and use the same policy when assembling public XX, YY and XY coherencies. Undo the UVFITS phase convention and remove same-antenna products before forming natural-weighted dirty images. The report compares all four real image planes over the valid horizon disk, including comparison to an independent bilinear aperture response. [CPU visibility and channel-axis results](results/aavs2-external-cpu.json) · [NPU visibility results](results/aavs2-external-npu.json) · [NPU dirty-image results](results/aavs2-external-dirty-images.json)

## Solar-direction transfer

```bash
python "$E/solar_aavs2.py" --download --data-dir "$D" --input "$D/aavs2_flagged_full.npz" --voltage-output "$D/aavs2_solar_full.npz" --report "$D/solar-host.json"
python src/ascend/dual_imager.py --device npu:0 --backend both --input "$D/aavs2_solar_full.npz" --output "$D/npu-solar.npz" --size 64 --spacing 0.5 --time-block 32 --fft asdsip --aperture bilinear --remove-auto --save-vis
python "$E/solar_aavs2.py" --data-dir "$D" --input "$D/aavs2_flagged_full.npz" --npu "$D/npu-solar.npz" --report "$D/solar-device.json" --figure "$D/solar.png"
```

The MIRIAD archive history records `uvaver line=channel,1,32,1,1`, selecting input channel 32 with width one. The archived `sfreq` is 0.1597412109 GHz. MFCAL used reference antenna 3, a unit-flux solar model, a 5–10,000 wavelength baseline selection and a single complex gain per receiver. The host applies the supplied gains to channel 17. It follows the released notebook's per-hand median amplitude filter and uses the original UVFITS flags. The resulting usable feeds number 239 X and 226 Y. The station notebook steers its raw field with negative phase. For this imager’s positive-phase, zenith-relative convention, the conversion is `conj(raw) × published_correction × exp(+2π i ν up/c)`. [Released calibration files and notebook](https://zenodo.org/records/10039078) · [MIRIAD line parameter definition](https://lweb.cfa.harvard.edu/sma/miriad/manuals/ATNFuserguide_US.pdf#page=32)

The search finds the maximum over the horizon first. A local maximization of the continuous parallel-hand beam then refines that maximum. The code computes an airless AltAz solar ephemeris for the actual HDF5 time at the integration midpoint. Device image-pixel separations and host subpixel positions derived from device FX covariances are separate measurements. This is a transfer of published gains between two channels of the same integration and the same solar calibrator. Independent-target astrometry and absolute flux accuracy require separate observations. [Host solar-direction result](results/aavs2-solar-cpu.json) · [NPU result](results/aavs2-solar-device.json)

Both NPU image paths peak in the same native pixel in XX and YY, 0.807703° from the ephemeris. Continuous beam maximization from the device FX covariances gives 0.004974° for XX and 0.007651° for YY. Using the same usable feeds before application of the published gains gives 0.204888° and 0.185380°, respectively. Across eight non-overlapping subintegrations the RMS separations from the full-integration peak were 0.015222° and 0.014264°. These within-snapshot variations exceed the full-integration ephemeris offsets.

![NPU solar image and offsets of the continuous XX and YY beam maxima](results/aavs2-solar.png)
