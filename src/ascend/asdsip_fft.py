"""Synchronous native ASDSIP inverse C2C transform for split-FP32 torch_npu images."""

from contextlib import ExitStack
import ctypes as ct
from functools import lru_cache
from math import prod

import torch

P = ct.c_void_p
I64 = ct.c_int64
I64P = ct.POINTER(I64)


@lru_cache(maxsize=1)
def _library():
    lib = ct.CDLL("libasdsip.so")
    # libasdsip links the ACLNN tensor API. Define all pointer-width arguments.
    functions = {
        "asdFftCreate": ([ct.POINTER(P)], ct.c_int),
        "asdFftSetStream": ([P, P], ct.c_int),
        "asdFftMakePlan2D": ([P, I64, I64, ct.c_int, ct.c_int, ct.c_int32], ct.c_int),
        "asdFftGetWorkspaceSize": ([P, ct.POINTER(ct.c_size_t)], ct.c_int),
        "asdFftSetWorkspace": ([P, P], ct.c_int),
        "asdFftExecC2C": ([P, P, P], ct.c_int),
        "asdFftDestroy": ([P], ct.c_int),
        "aclCreateTensor": (
            [I64P, ct.c_uint64, ct.c_int, I64P, I64, ct.c_int, I64P, ct.c_uint64, P],
            P,
        ),
        "aclDestroyTensor": ([P], ct.c_int),
    }
    for name, (args, result) in functions.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = result
    return lib


def _check(operation, *arguments):
    rc = operation(*arguments)
    if rc:
        raise RuntimeError(f"{operation.__name__} returned {rc}")


def positive_fft2(real, imag):
    """Unnormalised positive 2-D FFT along the last two (square grid) axes.

    ASDSIP 9.1.0 C2C operates on contiguous interleaved complex64. Only the
    batch/row/column descriptor interprets the packed FP32 storage as complex.
    """
    if (
        real.device.type != "npu"
        or real.device != imag.device
        or real.shape != imag.shape
        or real.ndim < 2
        or real.shape[-1] != real.shape[-2]
        or real.dtype != torch.float32
        or imag.dtype != torch.float32
        or real.numel() == 0
    ):
        raise ValueError(
            "expect matching nonempty FP32 NPU tensors with square trailing grids"
        )
    import torch_npu

    size = real.shape[-1]
    batch = prod(real.shape[:-2])
    if batch > 2**31 - 1:
        raise ValueError("batch exceeds ASDSIP's int32 plan limit")
    lib = _library()
    with torch_npu.npu.device(real.device), ExitStack() as cleanup:
        source = torch.stack((real, imag), -1).contiguous()
        output = torch.empty_like(source)
        stream = torch_npu.npu.current_stream(real.device)
        # Torch may enqueue producer ops through its host-side task queue.
        # Flush before dispatching through the external C ABI.
        stream.synchronize()
        handle = P()
        _check(lib.asdFftCreate, ct.byref(handle))
        cleanup.callback(_check, lib.asdFftDestroy, handle)
        _check(lib.asdFftSetStream, handle, stream.npu_stream)
        _check(lib.asdFftMakePlan2D, handle, size, size, 0x10, 0x11, batch)
        workspace_bytes = ct.c_size_t()
        _check(lib.asdFftGetWorkspaceSize, handle, ct.byref(workspace_bytes))
        workspace = torch.empty(
            max(1, workspace_bytes.value), device=real.device, dtype=torch.uint8
        )
        _check(lib.asdFftSetWorkspace, handle, workspace.data_ptr())
        dims = (I64 * 3)(batch, size, size)
        strides = (I64 * 3)(size * size, size, 1)
        tensors = []
        for buf in (source, output):
            desc = lib.aclCreateTensor(
                dims, 3, 16, strides, 0, 2, dims, 3, buf.data_ptr()
            )
            if not desc:
                raise RuntimeError("aclCreateTensor failed for ASDSIP C2C buffer")
            cleanup.callback(_check, lib.aclDestroyTensor, desc)
            tensors.append(desc)
        try:
            _check(lib.asdFftExecC2C, handle, *tensors)
        finally:
            stream.synchronize()
        # ASDSIP inverse C2C is unnormalised on this 9.1.0 backend.
        return output[..., 0], output[..., 1]
