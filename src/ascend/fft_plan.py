"""Reusable, synchronous ASDSIP plan for a fixed size, batch, device and stream."""

from contextlib import ExitStack
import ctypes as ct
from math import prod

import torch
import torch_npu

from asdsip_fft import _check, _library, P, I64


class FFTPlan:
    """Hold the ASDSIP handle and workspace until explicit close.

    A plan is owned by one imager on one thread. Keep both barriers at the
    torch_npu task queue / external C ABI boundary even when reusing the plan.
    """

    def __init__(self, data):
        if data.device.type != "npu" or data.ndim < 3:
            raise ValueError("expect packed NPU data [...,size,size,2]")
        self.device = data.device
        self.stream = torch_npu.npu.current_stream(self.device)
        self.size = data.shape[-2]
        batch = prod(data.shape[:-3])
        self.shape = (batch, self.size, self.size)
        if (
            not 0 < batch < 2**31
            or self.size <= 0
            or data.shape[-3:] != (self.size, self.size, 2)
        ):
            raise ValueError("invalid ASDSIP plan dimensions")
        self.closed = True
        lib = _library()
        with torch_npu.npu.device(self.device), ExitStack() as cleanup:
            self.handle = P()
            _check(lib.asdFftCreate, ct.byref(self.handle))
            cleanup.callback(_check, lib.asdFftDestroy, self.handle)
            _check(lib.asdFftSetStream, self.handle, self.stream.npu_stream)
            _check(
                lib.asdFftMakePlan2D,
                self.handle,
                self.size,
                self.size,
                0x10,
                0x11,
                batch,
            )
            n = ct.c_size_t()
            _check(lib.asdFftGetWorkspaceSize, self.handle, ct.byref(n))
            self.workspace = torch.empty(
                max(1, n.value), dtype=torch.uint8, device=self.device
            )
            _check(lib.asdFftSetWorkspace, self.handle, self.workspace.data_ptr())
            self.cleanup = cleanup.pop_all()
            self.closed = False

    def close(self):
        if not self.closed:
            with torch_npu.npu.device(self.device):
                self.cleanup.close()
                self.workspace = None
                self.closed = True

    def __call__(self, data, out=None):
        if (
            self.closed
            or data.device != self.device
            or data.dtype != torch.float32
            or not data.is_contiguous()
            or data.shape[-3:] != (self.size, self.size, 2)
            or data.numel() != 2 * prod(self.shape)
            or self.stream.npu_stream
            != torch_npu.npu.current_stream(self.device).npu_stream
        ):
            raise ValueError("ASDSIP data or stream does not match the live plan")
        lib = _library()
        with torch_npu.npu.device(self.device), ExitStack() as cleanup:
            if out is None:
                out = torch.empty(data.shape, device=data.device, dtype=data.dtype)
            elif (
                out.shape != data.shape
                or out.device != data.device
                or out.dtype != data.dtype
                or not out.is_contiguous()
                or abs(out.data_ptr() - data.data_ptr())
                < data.numel() * data.element_size()
            ):
                raise ValueError("need a disjoint contiguous FFT destination")
            dims = (I64 * 3)(*self.shape)
            strides = (I64 * 3)(self.size**2, self.size, 1)
            tensors = []
            for buf in (data, out):
                desc = lib.aclCreateTensor(
                    dims, 3, 16, strides, 0, 2, dims, 3, buf.data_ptr()
                )
                if not desc:
                    raise RuntimeError("aclCreateTensor failed for ASDSIP")
                cleanup.callback(_check, lib.aclDestroyTensor, desc)
                tensors.append(desc)
            self.stream.synchronize()
            try:
                _check(lib.asdFftExecC2C, self.handle, *tensors)
            finally:
                self.stream.synchronize()
            return out
