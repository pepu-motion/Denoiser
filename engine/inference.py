"""FP32 inference. Specialize dynamic AnimeSharp dimensions for each tile size."""

from functools import lru_cache
from pathlib import Path
import sys
import platform

import numpy as np
import onnxruntime as ort
from solver import kernels


def use_coreml():
    return (
        sys.platform == "darwin"
        and platform.machine() == "arm64"
        and "CoreMLExecutionProvider" in ort.get_available_providers()
    )


@lru_cache(maxsize=2)
def session(name, h, w):
    opts = ort.SessionOptions()
    opts.enable_mem_pattern = False
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if sys.platform == "win32":
        opts.intra_op_num_threads = 1
    if name == "anime":
        opts.add_free_dimension_override_by_name("h", h)
        opts.add_free_dimension_override_by_name("w", w)
    path = Path(__file__).parent / "models" / (name + ".onnx")
    if use_coreml():
        try:
            return ort.InferenceSession(
                str(path),
                opts,
                providers=[
                    (
                        "CoreMLExecutionProvider",
                        {
                            "ModelFormat": "MLProgram",
                            "MLComputeUnits": "ALL",
                            "RequireStaticInputShapes": "1",
                        },
                    ),
                    "CPUExecutionProvider",
                ],
            )
        except Exception as exc:
            print(f"Core ML unavailable for {name}: {exc}", file=sys.stderr)
    provider = "DmlExecutionProvider" if kernels() else "CPUExecutionProvider"
    runtime = ort.InferenceSession(str(path), opts, providers=[provider])
    if runtime.get_providers()[0] != provider:
        raise RuntimeError(f"{provider} unavailable")
    runtime.disable_fallback()
    return runtime


def run_model(name, tile):
    runtime = session(name, *tile.shape[:2])
    image = np.ascontiguousarray(tile.transpose(2, 0, 1)[None])
    return runtime.run(None, {"image": image})[0][0].transpose(1, 2, 0)
