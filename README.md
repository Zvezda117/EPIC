# LWA EPIC offline imaging on Ascend and CUDA

## Multi-scale power imaging on Ascend 910C

[研究入口](EPIC_WIDEFIELD.md) · [910C 实测](experiments/ascend_bank/README.md) · [EDA2 2023 观测图](experiments/ascend_power/results/eda23.pdf) · [数据恢复](RESULTS.md)

One set of integrated field moments can produce four baseline weightings. On a 512² grid with 2,048 AAVS2 frames, the second-order cyclic implementation took 32.47 ms for four scales and shared exact FX took 39.41 ms. FX led for a single scale and for the four-scale 4,100-frame comparison against this second-order implementation.

## Wide-field EPIC imaging

[中文项目说明与快速验证](EPIC_WIDEFIELD.md) · [主线对照及实验分析](experiments/epic_widefield/README.md) · [逐道数据](experiments/epic_widefield/results/comparison.csv)

The 5×5 complex voltage kernel jointly models fractional antenna positions and residual heights within a specified field of view. The CPU and Ascend 910C paths have been tested on TART and AAVS2 voltages. A synthetic 9178 example runs from this checkout. The CUDA replay includes a native FX reference check and awaits GPU validation.

## Ascend dual imaging

Run EPIC/MOFF and covariance-based three-dimensional FX on the same calibrated, channelized voltages. Both backends accept an explicit RF table in Hz. The CLI returns centred dirty images in XX, YY, real XY and imaginary XY order. Device tests cover Ascend 910C, public AAVS2 and TART station voltages, ATA X-band and DiFX S/X correlations.

- [TART 网格与图像误差实测](experiments/ascend/atlas/grid_sampling/moment_control.md) · [AAVS2 固定参数迁移与公开 UVFITS 对照](experiments/ascend/atlas/grid_transfer/README.md) · [RDV70 的 KP–ON 幅相残差](experiments/ascend/atlas/rdv_baseline/README.md)
- [12 月 2 日 RDV70 时延留出实验](experiments/ascend/atlas/rdv_delay/README.md) · [重启后 TART 同输入设备回放](experiments/ascend/atlas/restart/index.md)
- [全量公开数据对照与逐页图册（中文）](experiments/ascend/atlas/README.md) · [全量实测 Word 报告](experiments/ascend/atlas/Full-comparison-report-zh.docx)
- [首轮实验结论、限制与复现入口（中文）](experiments/ascend/RESULTS.md) · [Word 报告](experiments/ascend/Ascend-EPIC-FX-Report-zh.docx)
- [AAVS2 voltage, external UVFITS, and solar calibration replay](experiments/ascend/AAVS2.md)
- [EPIC aperture and native CANN SiP setup](src/ascend/EPIC_APERTURE.md)

```bash
python src/ascend/dual_imager.py --device npu:0 --input station.npz --output image.npz \
  --backend both --size 64 --spacing 0.5 --remove-auto --aperture epic --fft asdsip --save-vis
```

## CUDA baseline

This development branch preserves the local L-band adaptation of
[LWA_EPIC](https://github.com/epic-astronomy/LWA_EPIC), repairs its MOFF execution
path, and adds a native FP32 CUDA/cuBLAS FX imager for small arrays.

The starting point is `aiyuan/offline` at
`93aab8c88a756e0c0a3c145ff9e8980611e4d400`. The original CUDA comparison used the local
`phoenix` snapshot at `44bb9b43cf8a13a39e572e1a721b5e9473faf63f`. The new
[wide-field study](experiments/epic_widefield/README.md) also evaluates the
upstream `phoenix` model at `670d6da986a271fa13b07c2e6da3e9b266a729da`.
Historical `main` is
`0158349f246bd03d78df2f731a3acd21777b9a7a`. This branch does not merge those
different implementations or modify the upstream baselines.

## Start here

- [Current repair status and remaining scientific gates](docs/CORE_REPAIR_STATUS.md)
- [Dual RTX4090 repairs, tests, and MOFF entrypoint](docs/BATCH2_GPU_REPAIR.md)
- [Native FX build, data contract, and two-GPU NPZ runner](docs/FX_BACKEND.md)
- [Algorithm choice, original papers, and benchmark limits](docs/LBAND_ALGORITHM_CHOICE.md)
- [Original upstream README and build instructions](docs/README.md)

The FX path requires explicit physical antenna positions, RF frequencies,
direction vectors, IQ/phase conventions and voltage gains. It produces engineering
NPZ products. The legacy MOFF path requires known positive UTC and signed CNib
voltages; `scripts/run_moff_offline.sh` selects a separately built executable.
The Ascend experiments include compact result records. Observation files are fetched separately.
Workstation executable paths in the detailed notes describe the validation host;
build the code and configure those paths on another machine.

## Verification

On the validation host, the combined CPU and two-RTX4090 suite passes 46 tests.
The actual MOFF CUDA regression passes 22 cases repeated three times; tested
memcheck/racecheck/synccheck paths report no errors. Single-card, multiple-stream
and dual-card synthetic FITS reconstruction is identical.

```bash
bash src/fx/build.sh
EPIC_FX_TEST_GPU=1 EPIC_FX_TEST_TWO_GPU=1 \
  python3 -m unittest discover -s tests -v
```

GPU tests require two available CUDA devices. Without opt-in, GPU tests are
explicitly skipped; see `tests/gpu/README.md` for the production-kernel tests.
These results do not establish real-observation calibration, full-bandwidth
throughput or scientific readiness. Older experiment scripts and progress notes
are retained as history; use the current repair status for acceptance criteria.

## Existing dependency build fixes

The workstation has two small uncommitted header fixes inside nested submodules.
Their original submodule commits are retained; the fixes are distributed here as
patches instead of references to unpublished dependency commits. After recursive
submodule initialization, apply them once when building the legacy MOFF target:

```bash
git -C src/extern/RaftLib apply --check ../../../patches/raftlib-cstdint.patch
git -C src/extern/RaftLib apply ../../../patches/raftlib-cstdint.patch
git -C src/extern/RaftLib/git-dep/shm apply --check ../../../../../patches/shm-cstdint.patch
git -C src/extern/RaftLib/git-dep/shm apply ../../../../../patches/shm-cstdint.patch
```

The native FX backend is independent of those legacy Raft dependencies.
