"""The second look. Every box the detectors propose is cut out and judged again from three things: what it looks like up
close, where it lies on the sheet, and the words printed in and just above it. The answer is a class, or "not a region".

Plain NumPy on arrays from checker.npz; only the close-up pictures go through a small DINOv3 network.
"""

from __future__ import annotations

import re

import numpy as np

CLASSES = ["legend", "table", "notes", "drawing", "abbreviation", "title_block"]
CROP = 384          # close-ups are this many pixels square
LOWEST = 0.05       # detector boxes below this are not looked at
MOST = 60           # boxes looked at on one sheet

# word groups that tell the kinds of region apart
GROUPS = [re.compile(p) for p in (
    r"LEGEND|SYMBOL",
    r"ABBREV",
    r"NOTES?\b|KEYNOTE|REMARK|SPECIFICATION|INSTRUCTION",
    r"SCHEDULE|\bTABLE\b|CHECKLIST|SUMMARY|\bLIST\b|QUANTIT|\bCALC",
    r"\bPLANS?\b|SECTION|DETAIL|ELEVATION|SCALE|DIAGRAM|\bVIEW\b|PROFILE|ISOMETRIC|RISER",
    r"PROJECT|DRAWN|CHECKED|SHEET N|SHEET T|DESIGNED|DRAWING N|\bDWG|JOB N|CONSULTANT|ARCHITECTS?\b|ENGINEERS?\b|CLIENT",
    r"REVISION|\bREV\b|ISSUE|\bDATE\b|INDEX",
    r"\bKEY\b(?! ?NOTE)|LINETYPE|HATCH|MATERIALS?\b")]
NUMBERED = re.compile(r"^\W*(\d{1,3}|[A-Z])[.):]")
CODE = re.compile(r"^[A-Z][A-Z0-9./&]{0,6}$")
PAIR = re.compile(r"^[A-Z][A-Z0-9./&]{0,6}\s*[-=:]\s*\w+")


def iou(a, b) -> float:
    """overlap of two boxes given as x, y, width, height"""
    i = (max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
         * max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])))
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def drop_doubles(boxes: list, limit: float = 0.5) -> list:
    """boxes are [class, confidence, x, y, w, h]; of two boxes of one class that overlap, keep the surer one"""
    kept = []
    for b in sorted(boxes, key=lambda b: -b[1]):
        if not any(k[0] == b[0] and iou(k[2:], b[2:]) > limit for k in kept):
            kept.append(b)
    return kept


def merge(per_model: list[list], limit: float = 0.55, floor: float = 0.01) -> list:
    """one list from several detectors: boxes that agree are averaged, a box only one detector sees loses confidence"""
    groups = []
    boxes = [(m, b[0], b[1], b[2:]) for m, p in enumerate(per_model) for b in p if b[1] >= floor]
    for m, c, s, b in sorted(boxes, key=lambda z: -z[2]):
        best, most = None, limit
        for g in groups:
            if g["c"] == c and m not in g["m"]:
                v = iou(g["b"], b)
                if v > most:
                    best, most = g, v
        if best is None:
            groups.append({"c": c, "m": {m}, "s": s, "b": list(b)})
        else:
            w = best["s"] + s
            best["b"] = [(best["s"] * p + s * q) / w for p, q in zip(best["b"], b)]
            best["s"] = w
            best["m"].add(m)
    return [[g["c"], g["s"] / len(per_model), *g["b"]] for g in groups]


def _square(img, x0, y0, x1, y1):
    from PIL import Image

    q = img.crop((int(max(0, x0)), int(max(0, y0)), int(min(img.width, x1)), int(min(img.height, y1))))
    z = CROP / max(q.size)
    q = q.resize((max(1, round(q.width * z)), max(1, round(q.height * z))), Image.LANCZOS if z < 1 else Image.BICUBIC)
    c = Image.new("RGB", (CROP, CROP), (127, 127, 127))
    c.paste(q, ((CROP - q.width) // 2, (CROP - q.height) // 2))
    return np.asarray(c)


def _place(r: np.ndarray) -> np.ndarray:
    """r: class, confidence, x, y, w, h, page width, page height. Where the box lies and what overlaps it."""
    c, W, H = r[:, 0].astype(int), r[:, 6], r[:, 7]
    x, y, w, h = r[:, 2] / W, r[:, 3] / H, r[:, 4] / W, r[:, 5] / H
    s = np.clip(r[:, 1], 1e-4, 1 - 1e-4)
    ex = np.zeros((len(r), 10))
    for i in range(len(r)):
        for j in range(len(r)):
            if i == j:
                continue
            if iou(r[i, 2:6], r[j, 2:6]) > 0.5:
                ex[i, c[j]] = max(ex[i, c[j]], r[j, 1])
            a = (max(0, min(r[i, 2] + r[i, 4], r[j, 2] + r[j, 4]) - max(r[i, 2], r[j, 2]))
                 * max(0, min(r[i, 3] + r[i, 5], r[j, 3] + r[j, 5]) - max(r[i, 3], r[j, 3])))
            if c[i] == c[j]:
                ex[i, 6] = max(ex[i, 6], r[j, 1] * a / (r[i, 4] * r[i, 5] + 1e-9))
                ex[i, 7] = max(ex[i, 7], r[j, 1] * a / (r[j, 4] * r[j, 5] + 1e-9))
            elif a / (r[i, 4] * r[i, 5] + 1e-9) > 0.8:
                ex[i, 8] = max(ex[i, 8], r[j, 1])
        ex[i, 9] = len(r) / 60
    return np.column_stack([np.eye(6)[c], np.log(s / (1 - s)), x, y, w, h, np.log(w / h + 1e-6),
                            np.log(w * h + 1e-9), x + w, y + h, ex])


def _reading(r: np.ndarray, lines: list) -> tuple[np.ndarray, list[str], list[str]]:
    """What the printed lines say about each box. lines: [text, confidence, x, y, w, h] in page pixels.
    Returns 73 numbers a box, the heading words (just above, at the top, and the largest line) and all words."""
    F, heads, texts = np.zeros((len(r), 73), "float32"), [""] * len(r), [""] * len(r)
    if not lines:
        return F, heads, texts
    s = [q[0].upper() for q in lines]
    a = np.array([q[2:6] for q in lines], "float32")
    sure = np.array([q[1] for q in lines])
    cx, cy = a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2
    tall = a[:, 3] > 1.6 * a[:, 2]
    mh = float(np.median(a[:, 3]))
    kw = np.array([[bool(g.search(t)) for g in GROUPS] for t in s])
    nw = np.array([len(t.split()) for t in s])
    numbered, code, pair = (np.array([bool(p.match(t)) for t in s]) for p in (NUMBERED, CODE, PAIR))
    digits = np.array([sum(ch.isdigit() for ch in t) / max(1, len(t)) for t in s])
    nc = np.array([len(t) for t in s])
    short = nw <= 6
    for i in range(len(r)):
        x, y, w, h, W, H = r[i, 2:8]
        j = np.where((cx >= x) & (cx <= x + w) & (cy >= y) & (cy <= y + h))[0]
        j = j[np.argsort(a[j, 1])]
        above = np.where((cx >= x - 20) & (cx <= x + w + 20) & (cy < y) & (cy >= y - 3.5 * mh - 6))[0]
        above = above[np.argsort(-a[above, 1])][:2]
        top = j[:2]
        big = j[np.argsort(-a[j, 3] * (~tall[j]))][:1] if len(j) else j
        v = []
        for q in (top, above, big):
            v += list(kw[q].any(0) if len(q) else np.zeros(8))
        hs = j[short[j]]
        v += list(np.log1p(kw[hs].sum(0)) if len(hs) else np.zeros(8))
        v += [min(((cy[q] - y) / h for q in hs if kw[q, c]), default=1.0) for c in range(6)]
        v += list(kw[j].mean(0) if len(j) else np.zeros(8))
        n = len(j)
        v += [np.log1p(n), len(s) / 500]
        if n:
            hh = a[j, 3]
            _, cn = np.unique(np.round((a[j, 0] - x) / max(8, 0.02 * W)), return_counts=True)
            cn = np.sort(cn)[::-1]
            v += [nc[j].mean() / 40, np.median(hh) / H * 100, hh.max() / np.median(hh), numbered[j].mean(),
                  code[j].mean(), pair[j].mean(), (nw[j] >= 5).mean(), (nw[j] == 1).mean(), digits[j].mean(),
                  tall[j].mean(), sure[j].mean(), (a[j, 2] * a[j, 3]).sum() / (w * h), cn[0] / n, cn[:2].sum() / n,
                  len(cn) / n, (a[j, 0].min() - x) / w, (x + w - (a[j, 0] + a[j, 2]).max()) / w,
                  (a[j, 1].min() - y) / h, (y + h - (a[j, 1] + a[j, 3]).max()) / h, n * mh * mh * 40 / (w * h)]
        else:
            v += [0] * 20
        iy, ix, e = (cy >= y) & (cy <= y + h), (cx >= x) & (cx <= x + w), 3
        cut = [(iy & (a[:, 0] < x - e) & (a[:, 0] + a[:, 2] > x + e)).sum(),
               (iy & (a[:, 0] < x + w - e) & (a[:, 0] + a[:, 2] > x + w + e)).sum(),
               (ix & (a[:, 1] < y - e) & (a[:, 1] + a[:, 3] > y + e)).sum(),
               (ix & (a[:, 1] < y + h - e) & (a[:, 1] + a[:, 3] > y + h + e)).sum()]
        F[i] = v + [np.log1p(c) for c in cut] + [float(len(above) > 0)]
        heads[i] = " ".join(s[q] for q in [*above[::-1], *top, *big])
        texts[i] = " ".join(s[q] for q in j[:400])
    return F, heads, texts


def _pieces(text: str) -> list[str]:
    """3 to 5 letter pieces of each word, with a space at both ends of the word"""
    out = []
    for w in re.sub(r"\s\s+", " ", text).split():
        w = f" {w} "
        for n in (3, 4, 5):
            out.append(w[:n])
            k = 0
            while k + n < len(w):
                k += 1
                out.append(w[k:k + n])
            if k == 0:   # a word shorter than the piece counts once
                break
    return out


class Checker:
    def __init__(self, path, device: str = "cpu"):
        with np.load(path, allow_pickle=False) as z:
            self.z = {k: z[k] for k in z.files}
        self.words = {n: {w: i for i, w in enumerate(bytes(self.z[n + "_words"]).decode().split("\n"))}
                      for n in ("head", "text")}
        self.device, self.net = device, None

    def _look(self, img, r: np.ndarray) -> np.ndarray:
        """two close-ups a box (the box, and the box in its surroundings) through DINOv3-small"""
        import timm
        import torch

        if self.net is None:
            self.net = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0,
                                         img_size=CROP).eval().to(self.device)
        crops = []
        for x, y, w, h in r[:, 2:6]:
            for m in (0.06 * max(w, h) + 6, 0.5 * max(w, h) + 60):
                crops.append(_square(img, x - m, y - m, x + w + m, y + h + m))
        t = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2)
        mean, std = (torch.tensor(v, device=self.device).view(1, 3, 1, 1)
                     for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        out = []
        with torch.inference_mode():
            for i in range(0, len(t), 16):
                f = self.net.forward_features((t[i:i + 16].to(self.device).float() / 255 - mean) / std)
                out.append(torch.cat([f[:, 0], f[:, self.net.num_prefix_tokens:].mean(1)], 1).float().cpu().numpy())
        return np.concatenate(out).reshape(len(r), -1)

    def _topics(self, texts: list[str], kind: str) -> np.ndarray:
        z, words = self.z, self.words[kind]
        out = np.zeros((len(texts), len(z[kind + "_svd"])), "float32")
        for i, t in enumerate(texts):
            t = re.sub(r"\d+", "0", t).lower()
            count: dict[int, int] = {}
            for p in _pieces(t) if kind == "head" else re.findall(r"(?u)\b\w\w+\b", t):
                if p in words:
                    count[words[p]] = count.get(words[p], 0) + 1
            if count:
                j = np.array(list(count))
                v = (1 + np.log(np.array(list(count.values()), "float64"))) * z[kind + "_idf"][j]
                out[i] = (z[kind + "_svd"][:, j] * (v / np.sqrt((v * v).sum()))).sum(1)
        return out

    def _judge(self, X: np.ndarray) -> np.ndarray:
        """mean of two small networks and a set of trees -> chance of each class, and of "not a region" """
        z = self.z
        soft = lambda v: np.exp(v - v.max(1, keepdims=True)) / np.exp(v - v.max(1, keepdims=True)).sum(1, keepdims=True)
        Z = np.clip((X - z["mean"]) / z["scale"], -8, 8)
        nets = [soft(np.maximum(Z @ z[f"net{i}_w0"] + z[f"net{i}_b0"], 0) @ z[f"net{i}_w1"] + z[f"net{i}_b1"])
                for i in (0, 1)]
        score = np.tile(z["tree_base"].astype("float64"), (len(X), 1))
        start = z["tree_start"]
        for i, x in enumerate(X.astype("float64")):
            at = start.copy()
            while True:
                go = ~z["tree_leaf"][at]
                if not go.any():
                    break
                q = at[go]
                at[go] = start[go] + np.where(x[z["tree_feature"][q]] <= z["tree_cut"][q], z["tree_left"][q],
                                              z["tree_right"][q])
            score[i] += z["tree_value"][at].reshape(-1, 7).sum(0)
        return ((nets[0] + nets[1]) / 2 + soft(score)) / 2

    def __call__(self, img, boxes: list, lines: list) -> list:
        """boxes: [class, confidence, x, y, w, h] of the detectors -> the same, judged again"""
        boxes = drop_doubles([b for b in boxes if b[0] in CLASSES and b[1] >= LOWEST])[:MOST]
        if not boxes:
            return []
        r = np.array([[CLASSES.index(b[0]), *b[1:], img.width, img.height] for b in boxes], "float32")
        F, heads, texts = _reading(r, lines)
        look = (self._look(img, r).astype("float16").astype("float32") - self.z["pca_mean"]) @ self.z["pca"].T
        X = np.hstack([_place(r), look, F, self._topics(heads, "head") * 5, self._topics(texts, "text") * 5])
        p, out = self._judge(X.astype("float32")), []
        for i, b in enumerate(boxes):
            for j in np.argsort(-p[i, :6])[:2]:
                s = float(b[1] ** 0.15 * p[i, j] ** 0.85)
                if s > 0.002:
                    out.append([CLASSES[j], s, *b[2:]])
        return drop_doubles(out)
