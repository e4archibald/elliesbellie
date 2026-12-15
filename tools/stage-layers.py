"""Line up photos of one drawing at its stages, and take it apart into layers.

    python3 tools/stage-layers.py src/content/log/NAME FIRST.jpg … FINAL.jpg

The photos go in the order the drawing was made, the finished one last. Needs
Pillow, numpy, OpenCV, SciPy and scikit-image (pip install pillow numpy
opencv-python-headless scipy scikit-image). The photos are only read; keep
them in a backup, not in git.

It writes, beside NAME:

  NAME-1.jpg … NAME-N.jpg
      Each stage cleaned the way clean-sketch.py cleans a photo, then turned,
      scaled and cropped onto the finished one, so every stage lies exactly
      over the others: the gallery, and the two ends of the homepage slider.
  NAME-1-layer.png … NAME-N-layer.png
      What was drawn at that stage and nothing else, for the layered view on
      the entry page. Not pictures to look at but data, one thing per channel:
        red    how dark each new mark is (0 = bare paper)
        green  when it is drawn in, 0 … 254 through the stage: a line grows
               from where it meets the drawing so far, the way it was put down
               (255 away from the marks: never, as far as filtering can tell)
        blue   the marks blurred, for the shadow a layer casts when it is
               lifted off the page

Steps, in order:
  1. Clean every photo (clean-sketch.py's flat-field and paper).
  2. Line each earlier stage up with the finished photo. Features are matched
     on the page only (the table beyond its edge moves differently), then the
     fit is refined until every earlier mark lands on a mark in the finished
     drawing: a pencil line, once made, is still there at the end.
  3. Crop them all to one rectangle round the drawing, at least 3:4 so a card
     (which crops to 4:5) does not cut off a hand or a foot.
  4. For each stage keep only the marks that were not already there, and work
     out the order to draw them in.

A stage that adds almost nothing is reported: it is usually the same moment
photographed twice, and is better left out.
"""

import importlib.util
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from skimage.graph import MCP_Geometric

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("clean_sketch", HERE / "clean-sketch.py")
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
PAPER = cs.PAPER  # the soft white every cleaned drawing sits on, 0..1
PAPER_L = float(PAPER @ LUMA)

MARGIN = 0.06  # round the drawing, as a fraction of its height
ASPECT = 3 / 4  # the crop is at least this wide for its height
GIVE = 2  # px: a mark this close to an earlier one is that earlier mark
ALONG = 40  # px: how near a stage's own new lines old marks it went over can be
FLOOR = (0.04, 0.10)  # ink below the first is paper fibre; full strength by the second


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def ink_of(rgb: np.ndarray) -> np.ndarray:
    """How dark each pixel is against bare paper, 0..1, from a cleaned image."""
    return np.clip(1.0 - (rgb @ LUMA) / PAPER_L, 0.0, 1.0)


def marks(ink: np.ndarray, low: float = 0.07, high: float = 0.15) -> np.ndarray:
    """Pencil marks: everything above `low` that is joined to something above `high`."""
    lab, _ = ndi.label(ink > low, structure=np.ones((3, 3)))
    strong = np.unique(lab[ink > high])
    return np.isin(lab, strong[strong > 0])


def page_of(ink: np.ndarray) -> np.ndarray:
    """True on the sheet: drops the big dark regions at the border (the table
    beyond the page edge, the binding) and a band round them."""
    dark = (ink > 0.3).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    h, w = dark.shape
    off = np.zeros((h, w), bool)
    for j in range(1, n):
        x, y, bw, bh, area = stats[j]
        if area > 400 and (x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2):
            off |= lab == j
    off = cv2.dilate(off.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0
    off[:20], off[-20:], off[:, :20], off[:, -20:] = True, True, True, True
    return ~off


# ── 2. Registration ──────────────────────────────────────────────────────────


class Stage:
    def __init__(self, path: str):
        self.path = path
        self.rgb = np.asarray(cs.clean(cs.to_srgb(Image.open(path))), dtype=np.float32) / 255.0
        self.ink = ink_of(self.rgb)
        self.page = page_of(self.ink)
        self.marks = marks(self.ink) & self.page
        grey = np.round((1 - self.ink) * 255).astype(np.uint8)
        sift = cv2.SIFT_create(nfeatures=10000)
        self.kp, self.des = sift.detectAndCompute(grey, self.page.astype(np.uint8) * 255)


def matched(a: Stage, b: Stage) -> np.ndarray | None:
    """Homography taking a's pixels to b's, from features on the page."""
    if a.des is None or b.des is None:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(a.des, b.des, k=2)
    good = [m for m, *rest in pairs if rest and m.distance < 0.75 * rest[0].distance]
    if len(good) < 8:
        return None
    pa = np.float32([a.kp[m.queryIdx].pt for m in good])
    pb = np.float32([b.kp[m.trainIdx].pt for m in good])
    H, _ = cv2.findHomography(pa, pb, cv2.RANSAC, 3.0)
    return H


def refine(H: np.ndarray, pts: np.ndarray, dist: np.ndarray, clip: float = 25.0):
    """Nudge H until the earlier marks (pts) sit on the final's marks (dist is
    the distance from each pixel to the nearest final mark). A robust loss, so
    a smudge or a line rubbed out later does not pull the fit."""

    def residuals(p):
        q = pts @ np.append(p, 1.0).reshape(3, 3).T
        d = ndi.map_coordinates(dist, [q[:, 1] / q[:, 2], q[:, 0] / q[:, 2]], order=1, cval=clip)
        return np.minimum(d, clip)

    p = (H / H[2, 2]).ravel()[:8]
    scale = np.array([1e-3, 1e-3, 1, 1e-3, 1e-3, 1, 1e-6, 1e-6])
    for f_scale in (8.0, 3.0, 1.0):
        p = least_squares(residuals, p, loss="soft_l1", f_scale=f_scale, x_scale=scale, max_nfev=300).x
    r = residuals(p)
    return np.append(p, 1.0).reshape(3, 3), float(r.mean()), float(np.mean(r <= 1.5))


def register(stages: list[Stage]) -> list[np.ndarray]:
    """A homography for every stage onto the last one, last first, so each can
    also try going by way of the stage after it."""
    final = stages[-1]
    dist = ndi.distance_transform_edt(~final.marks).astype(np.float32)
    Hs = [np.eye(3)] * len(stages)
    rng = np.random.default_rng(0)
    for i in range(len(stages) - 2, -1, -1):
        s = stages[i]
        ys, xs = np.nonzero(s.marks)
        pick = rng.choice(len(xs), size=min(20000, len(xs)), replace=False)
        pts = np.stack([xs[pick], ys[pick], np.ones(len(pick))], 1).astype(np.float64)
        tries = {"direct": matched(s, final)}
        if i + 1 < len(stages) - 1:
            step = matched(s, stages[i + 1])
            tries["by way of the next stage"] = None if step is None else Hs[i + 1] @ step
        best = None
        for name, H in tries.items():
            if H is None:
                continue
            Hr, mean, close = refine(H, pts, dist)
            if best is None or mean < best[1]:
                best = (Hr, mean, close, name)
        if best is None:
            sys.exit(f"{s.path}: could not find the drawing in it to line up with the final photo")
        Hs[i] = best[0]
        print(f"  stage {i + 1}: {best[2]:.0%} of its marks within 1.5px of the final ({best[3]})")
        if best[2] < 0.6:
            print("    ! that is a poor fit: check the overlay before using it")
    return Hs


# ── 3. One frame for all of them ─────────────────────────────────────────────


def warp(s: Stage, H: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The stage's cleaned picture in the final's frame. Anything beyond its own
    page (the table, or outside the photo altogether) becomes bare paper, the
    colour of its own paper so there is no seam."""
    w, h = size
    paper = np.median(s.rgb[s.page & (s.ink < 0.03)], axis=0)
    rgb = cv2.warpPerspective(s.rgb, H, (w, h), flags=cv2.INTER_LANCZOS4, borderValue=paper.tolist())
    page = cv2.warpPerspective(s.page.astype(np.float32), H, (w, h), flags=cv2.INTER_LINEAR)
    page = cv2.GaussianBlur(page, (0, 0), 16)[..., None]
    return np.clip(rgb * page + paper * (1 - page), 0, 1)


def unbend(rgb: np.ndarray, dist: np.ndarray, cell: int = 80, reach: int = 120, search: int = 7) -> np.ndarray:
    """Undo what a homography cannot: a sketchbook page is not quite flat, and
    bends differently from one photo to the next. Over a grid, find the small
    shift that best lays this stage's marks on the final's (dist: distance to
    the nearest final mark), smooth those shifts into a gentle field, and
    move the picture along it."""
    h, w = dist.shape
    m = marks(ink_of(rgb))
    ys, xs = np.nonzero(m)
    near = np.minimum(dist, 6.0)
    gy, gx = np.arange(0, h + cell, cell), np.arange(0, w + cell, cell)
    field = np.full((len(gy), len(gx), 2), np.nan)
    shifts = [(ox, oy) for oy in range(-search, search + 1) for ox in range(-search, search + 1)]
    for j, cy in enumerate(gy):
        rows = np.abs(ys - cy) <= reach
        for i, cx in enumerate(gx):
            sel = rows & (np.abs(xs - cx) <= reach)
            if sel.sum() < 250:
                continue
            px, py = xs[sel], ys[sel]
            cost = np.array(
                [near[np.clip(py + oy, 0, h - 1), np.clip(px + ox, 0, w - 1)].mean() for ox, oy in shifts]
            ).reshape(2 * search + 1, 2 * search + 1)
            by, bx = np.unravel_index(np.argmin(cost), cost.shape)
            # only move where it clearly helps
            if cost[by, bx] > 0.9 * cost[search, search]:
                field[j, i] = 0.0
                continue
            sub = []
            for c, (a, b, d) in (
                (bx, cost[by, max(bx - 1, 0) : bx + 2] if 0 < bx < 2 * search else (0, 0, 0)),
                (by, cost[max(by - 1, 0) : by + 2, bx] if 0 < by < 2 * search else (0, 0, 0)),
            ):
                den = a - 2 * b + d
                sub.append(c - search + (0.5 * (a - d) / den if den > 1e-6 else 0.0))
            field[j, i] = sub
    if np.isnan(field).all():
        return rgb
    # outliers out, gaps filled from the neighbours, then smooth
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # empty neighbourhoods are expected
        for c in range(2):
            f = field[..., c]
            med = ndi.generic_filter(f, np.nanmedian, size=3, mode="nearest")
            f = np.where(np.isnan(f) | (np.abs(f - med) > 2.5), med, f)
            while np.isnan(f).any():
                g = ndi.generic_filter(f, np.nanmean, size=3, mode="nearest")
                f = np.where(np.isnan(f), g, f)
            field[..., c] = ndi.gaussian_filter(f, 1.0, mode="nearest")
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    at = [Y / cell, X / cell]
    dx = ndi.map_coordinates(field[..., 0], at, order=3, mode="nearest").astype(np.float32)
    dy = ndi.map_coordinates(field[..., 1], at, order=3, mode="nearest").astype(np.float32)
    return cv2.remap(rgb, X - dx, Y - dy, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)


def drawing_of(inks: list[np.ndarray]) -> np.ndarray:
    """The drawing itself: the biggest cluster of marks over all the stages.
    Anything apart from it (the binding, the page edge, a speck of graphite on
    the far side of the sheet) is not part of the drawing."""
    h, w = inks[-1].shape
    seen = np.zeros((h, w), bool)
    for ink in inks:
        m = marks(ink)
        lab, n = ndi.label(m, structure=np.ones((3, 3)))
        sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
        seen |= np.isin(lab, 1 + np.nonzero(sizes >= 150)[0])
    lab, n = ndi.label(ndi.distance_transform_edt(~seen) <= 40)
    weight = ndi.sum(seen, lab, index=np.arange(1, n + 1))
    return seen & (lab == 1 + int(np.argmax(weight)))


def wipe(rgb: np.ndarray, near: np.ndarray) -> np.ndarray:
    """Bare paper wherever there is a mark that is not near the drawing."""
    stray = ndi.binary_dilation(marks(ink_of(rgb), low=0.05, high=0.1) & ~near, iterations=3)
    out = rgb.copy()
    out[stray] = PAPER
    return out


def crop_box(drawing: np.ndarray) -> tuple[float, float, float, float]:
    """The drawing with an even margin all round. It may reach past the edge
    of the photo: everything out there is bare paper anyway."""
    ys, xs = np.nonzero(drawing)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pad = MARGIN * (y1 - y0)
    x0, x1, y0, y1 = x0 - pad, x1 + pad, y0 - pad, y1 + pad
    if (x1 - x0) < ASPECT * (y1 - y0):
        grow = (ASPECT * (y1 - y0) - (x1 - x0)) / 2
        x0, x1 = x0 - grow, x1 + grow
    return x0, y0, x1, y1


# ── 4. Layers ────────────────────────────────────────────────────────────────


def drop_specks(a: np.ndarray, min_area: int = 30) -> np.ndarray:
    lab, n = ndi.label(a > 0.08, structure=np.ones((3, 3)))
    if n == 0:
        return a
    sizes = ndi.sum(np.ones_like(a), lab, index=np.arange(1, n + 1))
    peaks = ndi.maximum(a, lab, index=np.arange(1, n + 1))
    keep = np.concatenate([[False], (sizes >= min_area) & (peaks >= 0.14)])
    near = ndi.binary_dilation(keep[lab], iterations=2)
    return a * near


def draw_order(a: np.ndarray, before: np.ndarray | None) -> np.ndarray:
    """When each mark of a layer is drawn, 0..1. Every connected run of marks
    grows outward along itself from one point, the way a pencil would lay it
    down: from where it touches the drawing so far, or for the first stage
    from its top. Runs start top to bottom, each a little before the last has
    finished, at one speed throughout."""
    h, w = a.shape
    m = a > 0.08
    if not m.any():
        return np.zeros_like(a)
    # half size: plenty for timing, and quick
    hh, ww = h // 2, w // 2
    small = m[: hh * 2, : ww * 2].reshape(hh, 2, ww, 2).any(axis=(1, 3))
    dom = ndi.binary_closing(small, structure=np.ones((5, 5))) | small
    lab, n = ndi.label(dom, structure=np.ones((3, 3)))
    yy, xx = np.mgrid[0:hh, 0:ww]
    if before is None or not before.any():
        key = yy.astype(np.float64)
    else:
        bsmall = before[: hh * 2, : ww * 2].reshape(hh, 2, ww, 2).any(axis=(1, 3))
        key = ndi.distance_transform_edt(~bsmall) * 1000 + yy
    idx = np.arange(1, n + 1)
    seeds = ndi.minimum_position(np.where(dom, key, np.inf), lab, idx)
    cost = np.where(dom, 1.0, -1.0)  # negative = impassable
    acc, _ = MCP_Geometric(cost, fully_connected=True).find_costs(seeds)
    acc = np.where(dom & np.isfinite(acc), acc, 0.0)
    length = ndi.maximum(acc, lab, idx)
    t = np.zeros((hh, ww))
    start = 0.0
    for j in sorted(range(n), key=lambda j: (seeds[j][0], seeds[j][1])):
        comp = lab == j + 1
        t[comp] = start + acc[comp]
        start += max(length[j], 4.0) * 0.85
    total = t.max() or 1.0
    t = t / total
    # back to full size, each pixel taking the time of the nearest run
    _, (iy, ix) = ndi.distance_transform_edt(~dom, return_indices=True)
    t = t[iy, ix]
    full = np.zeros((h, w))
    full[: hh * 2, : ww * 2] = np.repeat(np.repeat(t, 2, 0), 2, 1)
    if h > hh * 2:
        full[hh * 2 :] = full[hh * 2 - 1]
    if w > ww * 2:
        full[:, ww * 2 :] = full[:, ww * 2 - 1 : ww * 2]
    return full


def solid(m: np.ndarray, min_area: int = 20) -> np.ndarray:
    """Marks without the specks."""
    lab, n = ndi.label(m, structure=np.ones((3, 3)))
    if n == 0:
        return m
    sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
    return np.concatenate([[False], sizes >= min_area])[lab]


def owners(inks: list[np.ndarray], fa: np.ndarray) -> np.ndarray:
    """For every pixel of the finished drawing, the stage its mark was first
    made at: the earliest photo with a mark there, give or take what the
    alignment could not get exactly. Small bits that would otherwise go to a
    later stage but lie along an earlier mark (the same line gone over again,
    a little wider) go with that mark instead."""
    n = len(inks)
    owner = np.full(fa.shape, n - 1)
    for k in range(n - 2, -1, -1):
        owner[ndi.binary_dilation(solid(marks(inks[k])), iterations=GIVE)] = k
    drawn = fa > 0.08
    for k in range(1, n):
        lab, cnt = ndi.label(drawn & (owner == k), structure=np.ones((3, 3)))
        if cnt == 0:
            continue
        idx = np.arange(1, cnt + 1)
        sizes = ndi.sum(np.ones_like(fa), lab, idx)
        d, (iy, ix) = ndi.distance_transform_edt(~(drawn & (owner < k)), return_indices=True)
        closest = ndi.minimum(d, lab, idx)
        where = ndi.minimum_position(d, lab, idx)
        for j in np.nonzero((sizes < 300) & (closest <= 16))[0]:
            y, x = where[j]
            owner[lab == j + 1] = owner[iy[y, x], ix[y, x]]
    return owner


def layers(inks: list[np.ndarray]) -> list[np.ndarray]:
    """For every stage an RGB layer (see the top of this file).

    Every mark of the finished drawing goes to the stage it was first made at,
    as dark as it ended up, so the layers put back together are the finished
    drawing. Going over a line again later does not move it. A new line drawn
    over old marks is different: where it runs across or along them (a box
    edge through the scribbled circles of a head) the old layer keeps only the
    old marks' own darkness and the rest goes to the new line's stage, so the
    new line is not left with gaps. A mark made and then rubbed out stays with
    its own stage."""
    n = len(inks)
    fa = inks[-1] * smoothstep(*FLOOR, inks[-1])
    owner = owners(inks, fa)
    # Each earlier photo's marks, scaled to how dark the same marks are in the
    # final photo (photos differ), and widened by what the alignment may miss.
    dark = []
    for k in range(n - 1):
        ink = inks[k] * smoothstep(*FLOOR, inks[k])
        both = (ink > 0.15) & (fa > 0.15)
        gain = float(np.median(fa[both] / ink[both])) if both.sum() > 500 else 1.0
        dark.append(ndi.maximum_filter(np.clip(ink * gain, 0, 1), size=2 * GIVE + 1))
    dark.append(fa)
    # Near each stage's own new lines: an old mark there that came out darker
    # at that stage was drawn over by them. Elsewhere it was only gone over.
    near_new = [None] + [ndi.distance_transform_edt(~((owner == k) & (fa > 0.08))) <= ALONG for k in range(1, n)]
    alpha = [np.where(owner == k, fa, 0.0) for k in range(n)]
    for j in range(n - 1):
        mine = owner == j
        own = np.minimum(fa, dark[j])
        rest = 1 - (1 - fa) / np.maximum(1 - own, 1e-3)
        taken = np.zeros(fa.shape, bool)
        for k in range(j + 1, n):
            sel = mine & ~taken & near_new[k] & (fa - own > 0.12) & (dark[k] > own + 0.12)
            alpha[j][sel] = own[sel]
            alpha[k][sel] = np.maximum(alpha[k][sel], rest[sel])
            taken |= sel
    gone_from_final = smoothstep(2.0, 4.0, ndi.distance_transform_edt(~solid(marks(inks[-1]))))
    out = []
    before = np.zeros(fa.shape, bool)
    amounts = []
    for k, ink in enumerate(inks):
        a = alpha[k]
        if k < n - 1:
            lost = ink * smoothstep(*FLOOR, ink) * gone_from_final
            if k:
                lost *= smoothstep(GIVE, GIVE + 2.0, ndi.distance_transform_edt(~before))
            a = np.maximum(a, lost)
        a = drop_specks(a)
        t = draw_order(a, before if k else None)
        # Times spread a few pixels past each mark, so that texture filtering
        # does not mix a mark's time with bare paper's. Bare paper is 255, the
        # end of the stage: where a small, blurred copy does mix them, a faint
        # edge comes in a little late rather than ahead of its line.
        band = ndi.binary_dilation(a > 0.02, iterations=6)
        g = np.where(band, np.round(t * 254), 255)
        shadow = np.clip(cv2.GaussianBlur(a.astype(np.float32), (0, 0), 5) * 3, 0, 1)
        out.append(np.stack([np.round(a * 255), g, np.round(shadow * 255)], -1).astype(np.uint8))
        amounts.append(float(a.sum()))
        before |= solid(marks(ink))
    total = sum(amounts) or 1.0
    for k, amount in enumerate(amounts):
        share = amount / total
        flag = "   ! almost nothing new: the same stage twice?" if k and share < 0.03 else ""
        print(f"  stage {k + 1}: {share:.0%} of all the marks{flag}")
    return out


def save_jpeg(rgb: np.ndarray, path: Path) -> None:
    im = Image.fromarray(np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB")
    im = cs.fit(im)
    im.save(path, "JPEG", quality=84, optimize=True, progressive=True, subsampling="4:2:0")


def main() -> None:
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    name, *photos = sys.argv[1:]
    out = Path(name)
    print("cleaning")
    stages = [Stage(p) for p in photos]
    print("lining up")
    Hs = register(stages)
    h, w = stages[-1].ink.shape
    drawing = drawing_of([ink_of(warp(s, H, (w, h))) for s, H in zip(stages, Hs)])
    # Frame it, and scale to a 2000px long edge at most, in the same warp.
    x0, y0, x1, y1 = crop_box(drawing)
    scale = min(1.0, cs.LONG_EDGE / max(x1 - x0, y1 - y0))
    frame = np.array([[scale, 0, -x0 * scale], [0, scale, -y0 * scale], [0, 0, 1]])
    size = (round((x1 - x0) * scale), round((y1 - y0) * scale))
    near = cv2.warpPerspective(
        (ndi.distance_transform_edt(~drawing) <= 60).astype(np.uint8), frame, size, flags=cv2.INTER_NEAREST
    ).astype(bool)
    pictures = [warp(s, frame @ H, size) for s, H in zip(stages, Hs)]
    dist = ndi.distance_transform_edt(~marks(ink_of(pictures[-1]))).astype(np.float32)
    pictures = [unbend(p, dist) for p in pictures[:-1]] + [pictures[-1]]
    pictures = [wipe(p, near) for p in pictures]
    print(f"  {size[0]} x {size[1]}")
    print("taking it apart")
    maps = layers([ink_of(p) for p in pictures])
    for k, (pic, m) in enumerate(zip(pictures, maps), 1):
        save_jpeg(pic, out.parent / f"{out.name}-{k}.jpg")
        Image.fromarray(m, "RGB").save(out.parent / f"{out.name}-{k}-layer.png", optimize=True)
        print(f"  {out.name}-{k}.jpg, {out.name}-{k}-layer.png")


if __name__ == "__main__":
    main()
