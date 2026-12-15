"""Local image processing for the desktop worker."""

from concurrent.futures import ThreadPoolExecutor
import os
import time
import uuid

import cv2
import numpy as np

import denoise as DN
import upscale as UP

MODEL = dict(
    key="animesharp4-2x",
    scale=2,
    title="AnimeSharp V4",
    neural=True,
    note="Чёткие линии и ровные заливки, лучший выбор для иллюстраций",
    licence="CC BY-NC-SA 4.0",
)
MAX_OUT_MP = 64
KEEP_RESULTS = 6
RESULTS = []


def decode(data):
    rgb, alpha, _ = decode_with_color(data)
    return rgb, alpha


def decode_with_color(data):
    im, kinds, blocks = cv2.imdecodeWithMetadata(
        np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED
    )
    # OpenCV keeps the source RGB numbers. Preserve their color interpretation,
    # without forwarding EXIF, orientation, location or stale dimensions.
    color = {}
    for kind, block in zip(kinds, blocks):
        if kind == cv2.IMAGE_METADATA_ICCP and block.tobytes()[16:20] == b"RGB ":
            color[int(kind)] = block
        elif kind == cv2.IMAGE_METADATA_CICP and block.size == 4:
            color[int(kind)] = block
    if im is None:
        raise ValueError("Не удалось прочитать файл как изображение")
    scale = 65535.0 if im.dtype == np.uint16 else 255.0
    im = im.astype(np.float32) / scale
    alpha = None
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:
        alpha, im = im[..., 3], im[..., :3]
    return np.ascontiguousarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), alpha, color


def encode(rgb, alpha, bits, color=None):
    q = 65535.0 if bits == 16 else 255.0
    o = (
        np.clip(rgb[..., ::-1] * q, 0, q)
        .round()
        .astype(np.uint16 if bits == 16 else np.uint8)
    )
    if alpha is not None:
        o = np.dstack([o, np.clip(alpha * q, 0, q).round().astype(o.dtype)])
    params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    if color:
        ok, buf = cv2.imencodeWithMetadata(
            ".png", o, list(color), list(color.values()), params
        )
    else:
        ok, buf = cv2.imencode(".png", o, params)
    if not ok:
        raise RuntimeError("Не удалось сохранить PNG")
    return buf.tobytes()


def process(data, clean, sharpen, up, *, work, set_progress):
    rgb, alpha, color = decode_with_color(data)
    h, w = rgb.shape[:2]
    if up and up != MODEL["key"]:
        raise ValueError("Неизвестный апскейлер: " + up)
    s = MODEL["scale"] if up else 1
    if w * s * h * s > MAX_OUT_MP * 1e6:
        raise ValueError(
            f"Результат {w * s}×{h * s} слишком большой (больше {MAX_OUT_MP} Мп). Выберите меньшее увеличение."
        )
    if not clean and not up:
        raise ValueError("Включите очистку или увеличение")
    steps, t0 = [], time.time()
    out = rgb
    if clean:
        set_progress("Очистка шума", 0.1)
        a = DN.build_parser().parse_args([])
        a.sigma, a.sharpen = float(clean), float(sharpen)
        t = time.time()
        out = DN.denoise(out, a)
        steps.append({"name": "Очистка", "seconds": round(time.time() - t, 1)})
    if up:
        t = time.time()
        set_progress("Увеличение", 0.0)
        out = UP.upscale(out, progress=lambda f: set_progress("Увеличение", f))
        if alpha is not None:
            alpha = np.clip(
                cv2.resize(alpha, (w * s, h * s), interpolation=cv2.INTER_CUBIC), 0, 1
            )
        steps.append({"name": MODEL["title"], "seconds": round(time.time() - t, 1)})
    set_progress("Сохранение", 0.9)
    os.makedirs(work, exist_ok=True)
    rid = uuid.uuid4().hex[:12]

    def save(bits):
        with open(os.path.join(work, f"{rid}_{bits}.png"), "wb") as f:
            f.write(encode(out, alpha, bits, color))

    # Limit peak RAM on very large images.
    if out.shape[0] * out.shape[1] <= 16_000_000:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(save, (8, 16)))
    else:
        save(8)
        save(16)
    RESULTS.append(rid)
    while len(RESULTS) > KEEP_RESULTS:
        old = RESULTS.pop(0)
        for bits in (8, 16):
            try:
                os.remove(os.path.join(work, f"{old}_{bits}.png"))
            except OSError:
                pass
    return {
        "id": rid,
        "src": [w, h],
        "out": [out.shape[1], out.shape[0]],
        "seconds": round(time.time() - t0, 1),
        "steps": steps,
    }
