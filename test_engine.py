"""Check the actual exported alpha planes and the packaged GPU solver."""

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(
    0,
    str(
        Path(sys.executable).parents[2 if sys.platform == "darwin" else 1] / "denoiser"
    ),
)
import solver
import app

rgb, _, color = app.decode_with_color(Path("assets/source.png").read_bytes())
icc = cv2.IMAGE_METADATA_ICCP
assert icc in color
for bits in (8, 16):
    demo = Path(f"assets/demo_{bits}.png").read_bytes()
    encoded = app.encode(rgb[:32, :48], None, bits, color)
    for data in (demo, encoded):
        _, kinds, blocks = cv2.imdecodeWithMetadata(
            np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED
        )
        assert dict(zip(kinds, blocks))[icc].tobytes() == color[icc].tobytes()
print("Display P3 profile preserved in demo and PNG 8/16")

src = cv2.imread("assets/icon.png", cv2.IMREAD_UNCHANGED)
alpha = src[..., 3].astype(np.float32) / 255
expected = np.clip(cv2.resize(alpha, (512, 512), interpolation=cv2.INTER_CUBIC), 0, 1)
assert expected.min() == 0 and expected.max() == 1
assert ((expected > 0) & (expected < 1)).any()
for bits in [8, 16]:
    png = cv2.imread(str(Path(sys.argv[1]) / f"{bits}.png"), cv2.IMREAD_UNCHANGED)
    assert png.dtype == np.dtype(f"uint{bits}")
    np.testing.assert_array_equal(png[..., 3], (expected * (2**bits - 1)).round())
print("RGBA 8/16 alpha OK")

if solver.kernels() or sys.platform == "darwin":
    rng = np.random.default_rng(42)
    h, w = 53, 75
    image = rng.random((h, w, 3), np.float32)
    d = rng.random((h, w), np.float32) + 0.02
    wx = rng.random((h, w - 1), np.float32)
    wy = rng.random((h - 1, w), np.float32)
    args = (image, d, wx, wy, 10.0, SimpleNamespace(cg_iters=500, tol=2e-4))
    ref, it = solver.solve_cpu(*args)
    result, steps = solver.solve(*args)
    assert it == steps
    np.testing.assert_allclose(result, ref, rtol=0, atol=1e-7)
    print(
        "Solver OK",
        solver.kernels()[0].device.name if solver.kernels() else "macOS CPU",
    )
