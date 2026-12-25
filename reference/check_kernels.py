"""Check the Win64 Gemma 3 kernels against independent CPU PyTorch formulas."""
from contextlib import contextmanager
import ctypes as C
import json
from math import prod
from pathlib import Path

import torch

PTR, U32 = C.c_void_p, C.c_uint32
DLL = Path(__file__).resolve().parents[1] / "build" / "projection_test.dll"


class Linear(C.Structure):
    _fields_ = [("matrix", PTR), ("x", PTR), ("y", PTR),
                ("n", U32), ("rows", U32), ("cols", U32)]


class Attention(C.Structure):
    _fields_ = [("q", PTR), ("k", PTR), ("v", PTR), ("scores", PTR),
                ("n", U32), ("window", U32), ("mode", U32)]


def call(fn, *args, expected=0):
    code = fn(*args)
    if code != expected:
        raise AssertionError(f"{fn.__name__} returned {code}, expected {expected}")


@contextmanager
def guarded(*shape):
    """Misalign each output by one float and detect writes beyond either end."""
    storage = torch.full((prod(shape) + 2,), float("nan"), dtype=torch.float32)
    storage[0], storage[-1] = -123456., 123456.
    yield storage[1:-1].view(shape)
    if storage[0] != -123456. or storage[-1] != 123456.:
        raise AssertionError(f"Canary overwritten around {shape}")


@torch.inference_mode()
def check_kernels(dll):
    signatures = {
        "cpu_features": (), "rope_prepare": (PTR, U32, U32, U32),
        "rope_apply": (PTR, PTR, U32, U32), "rms_norm": (PTR, PTR, PTR, U32, U32),
        "gelu_tanh": (PTR, C.c_uint64), "softmax_f32": (PTR, U32),
        "linear_f32": (PTR, U32), "attention_f32": (PTR,),
        "gate_avx2": (PTR, U32, PTR, U32), "attention_suffix": (PTR, U32),
    }
    for name, args in signatures.items():
        fn = getattr(dll, name)
        fn.argtypes, fn.restype = args, U32
    fast = (dll.cpu_features() & 7) == 7
    modes = (0, 1, 2) if fast else (0, 1)
    rng = torch.Generator(device="cpu").manual_seed(5900)
    errors = {}

    def random(*shape):
        return torch.randn(shape, dtype=torch.float32, generator=rng)

    def compare(label, actual, reference, atol, rtol=0.):
        torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol,
                                   msg=lambda message: f"{label}: {message}")
        errors[label] = max(errors.get(label, 0.), (actual - reference).abs().max().item())

    for width in (256, 1152):
        x = random(5, width) * torch.tensor([0., 1e-5, 1., 16., 1000.])[:, None]
        weight = (random(width) / 3).bfloat16()
        weight[0] = -1
        ref = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * (1 + weight.float())
        with guarded(*x.shape) as y:
            for src in (x, y):
                if src is y:
                    y.copy_(x)
                call(dll.rms_norm, weight.data_ptr(), src.data_ptr(), y.data_ptr(), width, len(x))
                compare("rms_norm", y, ref, 3e-6, 4e-6)
            # Four Q heads may be passed as four 256-wide rows per token.
            limit = 4 * 32768 if width == 256 else 32768
            for size, count in ((255, 1), (width, 0), (width, limit + 1)):
                call(dll.rms_norm, weight.data_ptr(), x.data_ptr(), y.data_ptr(), size, count, expected=87)

    for x in (torch.tensor([-0.5]), torch.linspace(-12., 12., 1025)):
        with guarded(len(x)) as y:
            y.copy_(x)
            call(dll.gelu_tanh, y.data_ptr(), len(x))
            compare("gelu_tanh", y, torch.nn.functional.gelu(x, approximate="tanh"), 2e-6, 2e-6)
    for x in (torch.tensor([1.]), torch.full((17,), -1e4),
              torch.tensor([1e4, 1e4, 9999., -1e4]), random(32768)):
        with guarded(len(x)) as y:
            y.copy_(x)
            call(dll.softmax_f32, y.data_ptr(), len(x))
            compare("softmax_f32", y, x.softmax(0), 2e-7, 5e-6)
            if y.min() < 0 or abs(y.double().sum().item() - 1.) > 1e-5:
                raise AssertionError("Softmax output is not a probability distribution")
    sentinel = torch.ones(1, dtype=torch.float32)
    for fn, limit in ((dll.gelu_tanh, 32768 * 6912), (dll.softmax_f32, 32768)):
        for size in (0, limit + 1):
            call(fn, sentinel.data_ptr(), size, expected=87)

    # Keep phase multiplication in FP32. Check both complete position ranges.
    for base in (10000, 1000000):
        freq = 1. / (base ** (torch.arange(128).float() / 128))
        with guarded(32768, 256) as table:
            call(dll.rope_prepare, table.data_ptr(), 0, len(table), base)
            for pos in range(0, len(table), 4096):
                angles = torch.outer(torch.arange(pos, pos + 4096).float(), freq)
                ref = torch.cat((angles.cos(), angles.sin()), -1)
                compare(f"rope_prepare_{base}", table[pos:pos + 4096], ref, 1.2e-7)
            for start in (0, 511, 32765):
                with guarded(3, 256) as chunk:
                    call(dll.rope_prepare, chunk.data_ptr(), start, 3, base)
                    torch.testing.assert_close(chunk, table[start:start + 3], atol=0., rtol=0.)
                    phase = torch.outer(torch.arange(start, start + 3).float(), freq)
                    phase = phase[:, None, :].repeat(1, 1, 2)
                    for heads in (1, 4):
                        x = random(3, heads, 256)
                        rotated = torch.cat((-x[..., 128:], x[..., :128]), -1)
                        with guarded(*x.shape) as y:
                            y.copy_(x)
                            call(dll.rope_apply, y.data_ptr(), chunk.data_ptr(), 3, heads)
                            compare("rope_apply", y, x * phase.cos() + rotated * phase.sin(), 1e-6)
            call(dll.rope_prepare, table.data_ptr(), 32767, 2, base, expected=87)
            call(dll.rope_prepare, table.data_ptr(), 0, 1, 10001, expected=87)
            call(dll.rope_apply, table.data_ptr(), table.data_ptr(), 1, 1, expected=87)

    # Odd row counts exercise partition tails. A BF16 matrix is expanded to
    # FP32 before the reference product, matching the runtime's storage ABI.
    for n, rows, cols in ((1, 7, 1024), (9, 263, 1152), (3, 37, 6912)):
        matrix = (random(rows, cols) / cols ** 0.5).bfloat16()
        x = random(n, cols)
        ref = x @ matrix.float().T
        with guarded(n, rows) as y:
            desc = Linear(matrix.data_ptr(), x.data_ptr(), y.data_ptr(), n, rows, cols)
            for mode in (*modes, 3):
                y.fill_(float("nan"))
                call(dll.linear_f32, C.byref(desc), mode)
                compare(f"linear_mode_{mode}", y, ref, 2e-5, 2e-5)
            call(dll.linear_f32, C.byref(desc), 65, expected=87)
            desc.cols = 1023
            call(dll.linear_f32, C.byref(desc), 0, expected=87)

    # Position 512 (zero-based) must lose V[0] only in local attention.
    # A uniform last query makes its first channel exactly 1/513 or zero.
    # Only the last value has a nonzero second channel, exposing future leaks.
    n = 513
    q, k, v = random(n, 4, 256), random(n, 256), random(n, 256)
    q[-1].zero_()
    v[:, :2] = 0
    v[0, 0], v[-1, 1] = 1, 1
    scores = (q @ k.T) / 16
    positions = torch.arange(n)
    lag = positions[:, None] - positions[None, :]
    for window in (0, 512):
        visible = (lag >= 0) & (lag < (window or n))
        ref = scores.masked_fill(~visible[:, None, :], -torch.inf).softmax(-1) @ v
        with guarded(*q.shape) as out, guarded(n) as scratch:
            desc = Attention(out.data_ptr(), k.data_ptr(), v.data_ptr(), scratch.data_ptr(), n, window, 0)
            for mode in modes:
                desc.mode = mode
                out.copy_(q)
                call(dll.attention_f32, C.byref(desc))
                compare(f"attention_window_{window}_mode_{mode}", out, ref, 5e-6, 1e-5)
                if torch.count_nonzero(out[:-1, :, 1]) or (window and torch.count_nonzero(out[-1, :, 0])):
                    raise AssertionError("Attention included a masked value")
            desc.window = 511
            call(dll.attention_f32, C.byref(desc), expected=87)
    if fast:
        # Fused AVX2 GELU and product must match two separate FP32 operations,
        # for both the serial path and the real concurrent pool.
        for n in (1, 10, 63, 128):
            x, up = random(n, 6912) * 4, random(n, 6912)
            ref = x.clone()
            call(dll.gelu_tanh, ref.data_ptr(), ref.numel())
            ref.mul_(up)
            with guarded(*x.shape) as out:
                for mode in (2, 3, 12):
                    out.copy_(x)
                    call(dll.gate_avx2, out.data_ptr(), x.numel(), up.data_ptr(), mode)
                    if not torch.equal(out.view(torch.int32), ref.view(torch.int32)):
                        raise AssertionError(f"GELU product changed bits at {n=} {mode=}")
                    compare("gate_avx2", out, ref, 0)
        # A_N counts old and new rows. Only the final suffix of Q is writable.
        for past, new in ((0, 128), (511, 64), (4096, 12), (32764, 4)):
            length = past + new
            k, v, q = random(length, 256), random(length, 256), random(new, 4, 256)
            for window in (0, 512):
                with guarded(length) as scratch, guarded(*q.shape) as out:
                    for mode in (2, 3, 12):
                        out.copy_(q)
                        desc = Attention(out.data_ptr(), k.data_ptr(), v.data_ptr(),
                                         scratch.data_ptr(), length, window, mode)
                        call(dll.attention_suffix, C.byref(desc), past)
                        if mode == 2:
                            serial = out.clone()
                        compare("parallel_attention", out, serial, 0)
                    call(dll.attention_suffix, C.byref(desc), length, expected=87)
    return errors


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(check_kernels(C.WinDLL(str(DLL))), indent=2, allow_nan=False))
