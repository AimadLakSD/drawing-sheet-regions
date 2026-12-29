"""Find the regions of a drawing sheet: the drawing itself, legends, tables, notes, abbreviation lists
and the title block.

    python predict.py sheet.pdf                      # every page, boxes as JSON on stdout
    python predict.py sheet.pdf --pages 1 3 --draw out/   # pages 1 and 3, plus a picture of each
    python predict.py scan.png --draw out/           # an image works too
    python predict.py sheet.pdf --fast               # detectors only, no second look

Each box comes back in pixels of the rendered page and as fractions of its width and height (0 to 1),
so it can be drawn on a render of any size.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import ssl
import sys
import urllib.request
import warnings
from pathlib import Path

import checker as second_look
import words

WEIGHTS = Path(__file__).resolve().parent / "weights"
RELEASE = "https://github.com/AimadLakSD/drawing-sheet-regions/releases/download/v2.0/"
FILES = {  # fetched on first use, then checked against these sums
    "regions_960.pth": "9b5afb210cd11c52b3a3b8f5644fe207c36cbd9944e89b2c99f11b719c3e725b",
    "regions_768.pth": "fb2bc2de3a194b0592b09136bbc6c67c13395a0359b7303363322a01680ae5fc",
    "checker.npz": "0bc477924108f4a9057e6a167fd2cd945fe5c62ee22d15dfe234268cdae1eca7",
}
LONG_EDGE = 2400     # pages are rendered so their longest side is this many pixels
DETECT_EDGE = 1536   # the detectors get the page at this size, as in training
HIDDEN = {"unknown"}  # a seventh class of the first version, no longer used
COLOURS = {"drawing": (31, 119, 180), "legend": (214, 39, 40), "table": (44, 160, 44),
           "notes": (255, 127, 14), "abbreviation": (148, 103, 189), "title_block": (23, 190, 207)}


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def fetch(name: str, folder: Path = WEIGHTS) -> Path:
    """the weights file, downloaded once from the release page"""
    path = folder / name
    if not path.exists():
        import certifi

        folder.mkdir(parents=True, exist_ok=True)
        part = folder / f"{name}.{os.getpid()}.part"
        print(f"downloading {name}", file=sys.stderr)
        safe = ssl.create_default_context(cafile=certifi.where())  # some Pythons on a Mac come without certificates
        try:
            with urllib.request.urlopen(RELEASE + name, context=safe) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f)
            if hashlib.sha256(part.read_bytes()).hexdigest() != FILES[name]:
                raise RuntimeError(f"the download of {name} was cut off or damaged: run again")
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[name]:
        raise RuntimeError(f"{path} is damaged or not the released file: delete it and run again")
    return path


class Model:
    """Two RF-DETR detectors and the second look. fast=True leaves the second look out."""

    def __init__(self, weights: Path = WEIGHTS, device: str | None = None, fast: bool = False,
                 reader: str | None = None):
        import torch
        from rfdetr import RFDETRMedium

        logging.getLogger("rf-detr").setLevel(logging.ERROR)   # it warns about speed on every start
        warnings.filterwarnings("ignore", message="OpenCV")    # not needed here
        self.device, self.reader = device or pick_device(), reader
        self.nets = []
        for name in ("regions_960.pth", "regions_768.pth"):
            f = fetch(name, weights)
            size = torch.load(f, map_location="cpu", weights_only=True)["model_config"]["resolution"]
            self.nets.append(RFDETRMedium(pretrain_weights=str(f), resolution=size, device=self.device))
        self.check = None if fast else second_look.Checker(fetch("checker.npz", weights), self.device)

    def candidates(self, img) -> list:
        """boxes of both detectors, joined: [class, confidence, x, y, w, h] in pixels of img"""
        from PIL import Image

        k = min(1, DETECT_EDGE / max(img.size))
        small = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
        found = []
        for net in self.nets:
            d, boxes = net.predict(small, threshold=0.001), []
            for (x0, y0, x1, y1), s, c in zip(d.xyxy, d.confidence, d.data["class_name"]):
                x0, y0, x1, y1 = (float(v) / k for v in (x0, y0, x1, y1))
                boxes.append([str(c), float(s), x0, y0, x1 - x0, y1 - y0])
            found.append(second_look.drop_doubles([b for b in boxes if b[0] not in HIDDEN]))
        return second_look.merge(found)

    def boxes(self, img) -> list:
        found = self.candidates(img)
        return self.check(img, found, words.read(img, self.reader)) if self.check else second_look.drop_doubles(found)


def load_model(weights: Path = WEIGHTS, device: str | None = None, fast: bool = False) -> Model:
    return Model(weights, device, fast)


def check_file(path: Path) -> None:
    """stop early, before the models load, when the file cannot be read"""
    if path.suffix.lower() == ".pdf":
        import pymupdf
        with pymupdf.open(path) as doc:
            if doc.needs_pass:
                raise ValueError("it needs a password")
    else:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        Image.open(path).close()


def pages_of(path: Path, wanted: list[int] | None):
    """Yield (page number from 1, RGB image) for a PDF or an image file."""
    import numpy as np
    from PIL import Image, ImageOps

    if path.suffix.lower() != ".pdf":
        Image.MAX_IMAGE_PIXELS = None               # big scans are normal here
        img = ImageOps.exif_transpose(Image.open(path))
        if img.mode.startswith("I"):                # a 16-bit grey scan
            img = Image.fromarray((np.asarray(img) >> 8).clip(0, 255).astype("uint8"))
        if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:  # clear paper is white, not black
            img = img.convert("RGBA")
            img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)
        img = img.convert("RGB")
        s = LONG_EDGE / max(img.size)
        yield 1, img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
        return
    import pymupdf

    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            if wanted and i not in wanted:
                continue
            s = LONG_EDGE / max(page.rect.width, page.rect.height)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(s, s), alpha=False)
            yield i, Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def tidy(boxes: list, width: int, height: int, conf: float) -> list[dict]:
    """[class, confidence, x, y, w, h] -> the dictionaries that are printed"""
    out = []
    for c, s, x, y, w, h in boxes:
        if s < conf or c in HIDDEN:
            continue
        x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(float(width), x + w), min(float(height), y + h)
        out.append({"label": c, "conf": round(s, 3), "box_px": [round(x0), round(y0), round(x1), round(y1)],
                    "box": [round(x0 / width, 4), round(y0 / height, 4), round(x1 / width, 4), round(y1 / height, 4)]})
    # one region sometimes gets two labels (say table 0.60 and notes 0.45): keep the stronger box and
    # record the other label as a second opinion rather than drawing both
    kept: list[dict] = []
    for b in sorted(out, key=lambda d: -d["conf"]):
        x0, y0, x1, y1 = b["box_px"]
        for k in kept:
            a0, b0, a1, b1 = k["box_px"]
            if second_look.iou((x0, y0, x1 - x0, y1 - y0), (a0, b0, a1 - a0, b1 - b0)) >= 0.8:
                k.setdefault("also", []).append({"label": b["label"], "conf": b["conf"]})
                break
        else:
            kept.append(b)
    return kept


def detect(model: Model, img, conf: float = 0.4) -> list[dict]:
    return tidy(model.boxes(img), img.width, img.height, conf)


def draw(img, boxes: list[dict], out: Path, max_side: int = 1800) -> None:
    from PIL import ImageDraw, ImageFont

    s = min(1.0, max_side / max(img.size))
    im = img.resize((round(img.width * s), round(img.height * s))) if s < 1 else img.copy()
    d = ImageDraw.Draw(im, "RGBA")
    lw = max(3, round(max(im.size) / 450))
    font = ImageFont.load_default(size=max(14, round(max(im.size) / 90)))
    for b in sorted(boxes, key=lambda d: d["label"] == "drawing", reverse=True):
        c = COLOURS.get(b["label"], (90, 90, 90))
        x0, y0, x1, y1 = (v * s for v in b["box_px"])
        d.rectangle([x0, y0, x1, y1], outline=c + (255,), width=lw, fill=c + (28,))
    taken: list = []
    for b in sorted(boxes, key=lambda d: -d["conf"]):   # labels on top, the surest first, none over another
        c = COLOURS.get(b["label"], (90, 90, 90))
        x0, y0, x1, y1 = (v * s for v in b["box_px"])
        tag = f"{b['label']} {b['conf']:.2f}"
        tw, th = d.textbbox((0, 0), tag, font=font)[2:]
        tx = max(0, min(x0, im.width - tw - 8))
        ty = y0 - th - 6 if y0 - th - 6 > 0 else y0 + lw
        if any(tx < r[2] and r[0] < tx + tw + 8 and ty < r[3] and r[1] < ty + th + 6 for r in taken):
            tx = max(0, min(x1, im.width) - tw - 8)     # that place is taken: use the right end of the top edge
        taken.append((tx, ty, tx + tw + 8, ty + th + 6))
        d.rectangle([tx, ty, tx + tw + 8, ty + th + 6], fill=c + (235,))
        d.text((tx + 4, ty + 2), tag, fill=(255, 255, 255), font=font)
    im.save(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file", type=Path, help="a PDF, PNG or JPEG")
    ap.add_argument("--pages", type=int, nargs="*", help="PDF pages to read, counting from 1 (default: all)")
    ap.add_argument("--conf", type=float, default=0.4, help="lowest confidence kept (default 0.4)")
    ap.add_argument("--draw", type=Path, help="folder to write a picture of each page with its boxes")
    ap.add_argument("--fast", action="store_true", help="detectors only: no text reading, no second look")
    ap.add_argument("--device", default=None, help="cpu, cuda or mps (default: the fastest available)")
    ap.add_argument("--weights", type=Path, default=WEIGHTS, help="folder that holds the three weights files")
    a = ap.parse_args()
    try:
        check_file(a.file)
    except (OSError, RuntimeError, ValueError) as e:
        ap.error(f"cannot read {a.file}: {e}")
    model = load_model(a.weights, a.device, a.fast)
    if a.draw:
        a.draw.mkdir(parents=True, exist_ok=True)
    found = 0
    for n, img in pages_of(a.file, a.pages):
        boxes = detect(model, img, a.conf)
        found += 1
        print(json.dumps({"file": a.file.name, "page": n, "width": img.width, "height": img.height,
                          "boxes": boxes}))
        if a.draw:
            draw(img, boxes, a.draw / f"{a.file.stem}_p{n}.png")
    if not found:
        print("no pages read", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
