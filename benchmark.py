"""Compare two packaged workers on the same input, including PNG I/O."""

import hashlib
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

import cv2
import numpy as np


def measure(folder):
    root = Path(folder).resolve()
    print(root, sum(p.stat().st_size for p in root.rglob("*") if p.is_file()), "bytes")
    res = root / "resources"
    out = Path("dist/results").resolve() / root.name
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile("../research/input/source.png", out / "input")
    start = time.perf_counter()
    with subprocess.Popen(
        [
            res / "python/python.exe",
            "-I",
            "-B",
            "-X",
            "utf8",
            "-u",
            res / "app/worker.py",
            res / "denoiser",
            out,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf8",
    ) as proc:
        ready = json.loads(proc.stdout.readline())
        print(ready["gpu"], "startup", round(time.perf_counter() - start, 3))
        for mode, clean, up in [
            ("clean", 18, False),
            ("up", 0, True),
            ("both", 18, True),
        ]:
            times = []
            for run in range(3):
                start = time.perf_counter()
                proc.stdin.write(
                    json.dumps(
                        dict(
                            clean=clean, sharpen=1.2, up="animesharp4-2x" if up else ""
                        )
                    )
                    + "\n"
                )
                proc.stdin.flush()
                while True:
                    msg = json.loads(proc.stdout.readline())
                    if "stage" not in msg:
                        break
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                times.append(round(time.perf_counter() - start, 3))
                print(mode, times[-1], json.dumps(msg["result"]))
                for bits in [8, 16]:
                    file = out / f"{msg['result']['id']}_{bits}.png"
                    dest = out / f"{mode}_{bits}.png"
                    if run == 0:
                        file.replace(dest)
                    else:
                        if (
                            hashlib.sha256(file.read_bytes()).digest()
                            != hashlib.sha256(dest.read_bytes()).digest()
                        ):
                            print("Repeat differs", bits)
                        file.unlink()
            print(mode, "median", statistics.median(times))


def compare(a, b):
    for name in ("clean", "up", "both"):
        for bits in (8, 16):
            f = Path("dist/results", a, f"{name}_{bits}.png")
            ref, new = [
                cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                for p in (f, Path("dist/results", b, f.name))
            ]
            assert ref is not None and new is not None
            assert ref.shape == new.shape and ref.dtype == new.dtype
            diff = cv2.absdiff(ref, new)
            peak = np.iinfo(ref.dtype).max
            print(
                f.name,
                "max",
                diff.max(),
                "MAE",
                round(diff.mean(), 6),
                "PSNR",
                cv2.PSNR(ref, new, peak),
                "changed %",
                round(np.count_nonzero(diff) * 100 / diff.size, 5),
                "pixels >1/255",
                np.any(diff > peak // 255, axis=2).sum(),
            )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        measure(sys.argv[1])
    else:
        compare(*sys.argv[1:])
