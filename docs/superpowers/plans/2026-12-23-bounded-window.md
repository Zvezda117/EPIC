# Bounded voltage window Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Reproduce the published wide-field comparison on CUDA and test a bounded common voltage window.

**Architecture:** Keep the existing aperture and GPU interface. Use a constrained linear window fit offline and compare each image with independently projected covariances.

**Tech Stack:** Python 3.12, NumPy, SciPy, PyTorch, CUDA, Astropy and h5py.

**Spec:** experiments/bounded_window/PROTOCOL.md

## Global Constraints

Do not modify old results. Preserve physical self-pair subtraction, explicit feed masks and both RF conventions. Keep raw data outside Git.

## Review Focus

- A swapped XY/YX baseline must fail an asymmetric complex test.
- A missing hand must stay zero.
- A direction just outside the design disk must be rejected.
- Continuous power correction must remain bounded between training pixels.
- Edge gain and full-map error must be reported independently.

### Task 1: Rebuild observations

- [x] Test a complex voltage and a known archive fringe in tests/test_bounded_data.py, run before implementation.
- [x] Implement channelize(raw), published_covariance(...) and a fresh archive-free CLI in experiments/bounded_window/prepare.py. Verify each channel against calibrated UVFITS.
- [x] Run python tests/test_bounded_data.py and the real-file reconstruction. Commit by path.

### Task 2: Fit bounded windows

- [x] Test center, footprint, off-grid bounds, missing feeds and explicit baseline sums in tests/test_bounded_window.py before implementation.
- [x] Implement design_window(xyz, ...), point and pair metrics in src/python/bounded_window.py. Compare to Gaussian and KB.
- [x] Run python tests/test_bounded_window.py and the old GPU tests. Commit by path.

### Task 3: Measure and report

- [x] Test aggregation and validation on missing hands and near-zero references in tests/test_bounded_study.py before the runner.
- [x] Implement experiments/bounded_window/study.py with CPU and CUDA comparisons, per-plane residuals, off-grid tests and provenance. Record accuracy and timings separately.
- [x] Check python tests/test_bounded_study.py and rerun the suite. Write results, instructions, thesis interpretation and link from EPIC_WIDEFIELD.md. Commit by path.

## Validation

Inspect full-band counts, finite residuals, device identity, timings and hashes. Report the boundary of each claim.
