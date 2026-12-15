"""Double precision, diagonally preconditioned conjugate gradient for the plateau stage."""

from functools import cache
from pathlib import Path

import numpy as np
import sys

if sys.platform == "win32":
    import pyopencl as cl


@cache
def kernels():
    if sys.platform != "win32":
        return None
    try:
        return build_kernels()
    except cl.Error as exc:
        print(f"OpenCL unavailable: {exc}", file=sys.stderr)
        return None


def build_kernels():
    devices = [
        d
        for p in cl.get_platforms()
        for d in p.get_devices(cl.device_type.GPU)
        if d.double_fp_config
    ]
    if not devices:
        return None
    device = max(devices, key=lambda d: ("RTX 4090" in d.name, d.global_mem_size))
    ctx = cl.Context([device])
    source = Path(__file__).with_suffix(".cl").read_text()
    program = cl.Program(ctx, source).build()
    return cl.CommandQueue(ctx), program.apply, program.step_x, program.step_p


def solve(image, d, wx, wy, lam, a):
    if sys.platform == "darwin":
        return solve_native(image, d, wx, wy, lam, a)
    if not kernels() or min(d.shape) < 2:
        return solve_cpu(image, d, wx, wy, lam, a)
    q, apply, step_x, step_p = kernels()
    h, w = d.shape
    n = np.int32(w * h)
    block = 256
    groups = (int(n) + block - 1) // block
    launch = q, (groups * block, 3), (block, 1)
    flags = cl.mem_flags

    def upload(data, dtype=np.float32):
        return cl.Buffer(
            q.context,
            flags.READ_ONLY | flags.COPY_HOST_PTR,
            hostbuf=np.ascontiguousarray(data, dtype),
        )

    def alloc(channels=3):
        return cl.Buffer(q.context, flags.READ_WRITE, int(n) * channels * 8)

    sums = np.empty((3, groups), np.float64)
    partial = cl.Buffer(q.context, flags.WRITE_ONLY, sums.nbytes)
    reduction = partial, cl.LocalMemory(8 * block)

    def read_sum():
        cl.enqueue_copy(q, sums, partial, is_blocking=True)
        return sums.sum(axis=1)

    weights = upload(d), upload(wx), upload(wy), np.int32(w), n, np.float64(lam)
    inv, r, p, ap, x = alloc(1), alloc(), alloc(), alloc(), alloc()
    cl.enqueue_fill_buffer(q, x, np.float64(0), 0, x.size)
    f = image.transpose(2, 0, 1)
    apply(*launch, upload(f, np.float64), r, *weights, np.int32(1), inv, p, *reduction)
    rz = read_sum()
    initial = np.maximum(rz, 1e-300)
    for it in range(1, a.cg_iters + 1):
        apply(*launch, p, ap, *weights, np.int32(0), inv, p, *reduction)
        alpha = rz / np.maximum(read_sum(), 1e-300)
        step_x(*launch, x, r, inv, p, ap, n, *alpha, *reduction)
        new = read_sum()
        if it % 20 == 0 and np.sqrt((new / initial).max()) < a.tol:
            break
        beta = new / np.maximum(rz, 1e-300)
        step_p(*launch, p, r, inv, n, *beta)
        rz = new
    correction = np.empty(f.shape, np.float64)
    cl.enqueue_copy(q, correction, x, is_blocking=True)
    correction += f
    return np.ascontiguousarray(correction.transpose(1, 2, 0), np.float32), it


def solve_cpu(image, d, wx, wy, lam, a):
    """Reference fallback when OpenCL double precision is unavailable."""
    f = image.transpose(2, 0, 1).astype(np.float64)
    d, wx, wy = (v.astype(np.float64) for v in (d, wx, wy))
    diag = d.copy()
    diag[:, 1:] += lam * wx
    diag[:, :-1] += lam * wx
    diag[1:] += lam * wy
    diag[:-1] += lam * wy
    inv = 1 / diag

    def smooth(u):
        out = np.zeros_like(u)
        fx = wx * (u[:, :, 1:] - u[:, :, :-1])
        out[:, :, 1:] += fx
        out[:, :, :-1] -= fx
        fy = wy * (u[:, 1:] - u[:, :-1])
        out[:, 1:] += fy
        out[:, :-1] -= fy
        return lam * out

    def dot(u, v):
        return (u * v).sum((1, 2), keepdims=True)

    x = np.zeros_like(f)
    r = -smooth(f)
    p = inv * r
    rz = dot(r, p)
    initial = np.maximum(rz, 1e-300)
    for it in range(1, a.cg_iters + 1):
        ap = d * p + smooth(p)
        alpha = rz / np.maximum(dot(p, ap), 1e-300)
        x += alpha * p
        r -= alpha * ap
        z = inv * r
        new = dot(r, z)
        if it % 20 == 0 and np.sqrt((new / initial).max()) < a.tol:
            break
        p = z + (new / np.maximum(rz, 1e-300)) * p
        rz = new
    return np.ascontiguousarray((f + x).transpose(1, 2, 0), np.float32), it


@cache
def native_function():
    import ctypes as ct

    lib = ct.CDLL(str(Path(__file__).with_name("solver_cpu.dylib")))
    fn = lib.denoiser_solve
    matrix = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    fn.argtypes = [matrix] * 5 + [
        ct.c_int,
        ct.c_int,
        ct.c_double,
        ct.c_int,
        ct.c_double,
    ]
    fn.restype = ct.c_int
    return fn


def solve_native(image, d, wx, wy, lam, a):
    h, w = d.shape
    if (
        image.shape != (h, w, 3)
        or wx.shape != (h, w - 1)
        or wy.shape != (h - 1, w)
        or h * w > 64_000_000
    ):
        raise ValueError("Invalid solver grid")
    arrays = [np.ascontiguousarray(x, np.float32) for x in (image, d, wx, wy)]
    out = np.empty_like(arrays[0])
    it = native_function()(*arrays, out, h, w, lam, a.cg_iters, a.tol)
    if it < 0:
        raise MemoryError("Unable to allocate solver workspace")
    return out, it
