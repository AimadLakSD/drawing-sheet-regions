"""Printed text of a sheet, read offline: Apple's text reader on a Mac, RapidOCR everywhere else.

The sheet is read in six overlapping tiles so that small print is not shrunk away. Every line comes back as
[text, confidence, x, y, w, h] in pixels of the sheet.
"""

from __future__ import annotations

import io
import sys

_engine = None


def _apple(im) -> list:
    import objc
    import Vision
    from Foundation import NSData

    b = io.BytesIO()
    im.save(b, "PNG", compress_level=1)
    d, out = b.getvalue(), []
    with objc.autorelease_pool():
        r = Vision.VNRecognizeTextRequest.alloc().init()
        r.setRecognitionLevel_(0)
        r.setUsesLanguageCorrection_(False)
        r.setRecognitionLanguages_(["en-US"])
        r.setMinimumTextHeight_(0.0)
        h = Vision.VNImageRequestHandler.alloc().initWithData_options_(NSData.dataWithBytes_length_(d, len(d)), None)
        ok, err = h.performRequests_error_([r], None)
        if not ok:
            raise RuntimeError(f"text reader failed: {err}")
        for q in r.results() or []:
            c, bb = q.topCandidates_(1)[0], q.boundingBox()
            out.append([str(c.string()), round(float(c.confidence()), 2), bb.origin.x * im.width,
                        (1 - bb.origin.y - bb.size.height) * im.height, bb.size.width * im.width,
                        bb.size.height * im.height])
    return out


def _rapid(im) -> list:
    global _engine
    import numpy as np

    if _engine is None:
        from rapidocr import RapidOCR
        _engine = RapidOCR(params={"Global.log_level": "error", "Global.max_side_len": 4000, "Global.use_cls": False,
                                   "Det.limit_side_len": 1920, "Det.limit_type": "max"})
    r = _engine(np.asarray(im.convert("RGB"))[:, :, ::-1])
    if r.txts is None:
        return []
    out = []
    for q, t, s in zip(r.boxes, r.txts, r.scores):
        x0, y0, x1, y1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
        out.append([t, round(float(s), 2), float(x0), float(y0), float(x1 - x0), float(y1 - y0)])
    return out


def reader_name() -> str:
    if sys.platform == "darwin":
        try:
            import Vision  # noqa: F401
            return "apple"
        except ImportError:
            pass
    return "rapidocr"


def _inside(a, b) -> float:
    i = (max(0, min(a[2] + a[4], b[2] + b[4]) - max(a[2], b[2]))
         * max(0, min(a[3] + a[5], b[3] + b[5]) - max(a[3], b[3])))
    return i / (min(a[4] * a[5], b[4] * b[5]) + 1e-9)


def read(img, reader: str | None = None) -> list:
    from PIL import Image

    im = img.convert("L")
    ocr, z = {"apple": (_apple, 2), "rapidocr": (_rapid, 2)}[reader or reader_name()]
    W, H = im.size
    tw, th, out = round(W * 0.4), round(H * 0.56), []
    for ty in (0, H - th):
        for tx in (0, (W - tw) // 2, W - tw):
            t = im.crop((tx, ty, tx + tw, ty + th)).resize((tw * z, th * z), Image.BICUBIC)
            for s, c, x, y, w, h in ocr(t):
                out.append([s, c, round(x / z + tx, 1), round(y / z + ty, 1), round(w / z, 1), round(h / z, 1)])
    out.sort(key=lambda q: -len(q[0]) * q[1])      # a line cut by a tile edge loses to the whole line
    kept: list = []
    for q in out:
        if not any(_inside(q, k) > 0.5 for k in kept):
            kept.append(q)
    return sorted(kept, key=lambda q: (q[3], q[2]))
