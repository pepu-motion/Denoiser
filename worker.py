import contextlib
import json
import pathlib
import sys

sys.path.insert(0, sys.argv[1])
import app
import solver
from inference import use_coreml

work = pathlib.Path(sys.argv[2])


def emit(**obj):
    print(json.dumps(obj), file=sys.__stdout__, flush=True)


def progress(stage, frac):
    emit(stage=stage, frac=frac)


emit(
    models=[app.MODEL],
    gpu=solver.kernels()[0].device.name
    if solver.kernels()
    else ("Core ML / CPU" if use_coreml() else "CPU"),
)
for line in sys.stdin:
    try:
        cfg = json.loads(line)
        data = (work / "input").read_bytes()
        if cfg.get("preview"):
            rgb, alpha, color = app.decode_with_color(data)
            (work / "preview.png").write_bytes(app.encode(rgb, alpha, 8, color))
            emit(preview=True)
            continue
        with contextlib.redirect_stdout(sys.stderr):
            result = app.process(data, work=work, set_progress=progress, **cfg)
        emit(result=result)
    except MemoryError:
        emit(error="Не хватает видеопамяти. Уменьшите масштаб.")
    except Exception as exc:
        emit(error=str(exc))
