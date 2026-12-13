"""
TSR (Thermographic Signal Reconstruction) for the cuff-release IR experiment.
Merged version: registration by the two triangle labels + background drift
correction + TSR + contrast curves over the 100 frames after release.

    python -m pip install numpy scipy matplotlib opencv-python
    python tsr_analysis.py              (add --reselect to draw the boxes again)

Boxes: if vessel_roi_analysis/selected_rois.npz (from select_vessel_rois.py)
exists it is reused. Otherwise you drag four boxes on frame REF_FRAME:
triangle 1, triangle 2, vessel, nearby skin (press Enter after each).
Data: temp4envi + temp4envi.hdr here or in ./Data.  Outputs: ./tsr_output_merged/
"""
from pathlib import Path
import csv, json, re, sys
import numpy as np
import matplotlib.pyplot as plt
import cv2
from matplotlib.widgets import RectangleSelector
from matplotlib.path import Path as MplPath
from numpy.polynomial import polynomial as P
from scipy import ndimage

# ----------------------------- settings --------------------------------------
DATA_FILE     = "temp4envi" if Path("temp4envi").exists() else "Data/temp4envi"
RELEASE_FRAME = 1350   # ESTIMATE from the vessel-skin temperature trend; not confirmed
N_FRAMES      = 100    # the frames right after release: RELEASE+1 .. RELEASE+100
ORDER         = 5      # polynomial order in log-log space
REF_FRAME     = 1850   # reference frame, used only when there is no saved selection
SAVED         = Path("Output/vessel_roi_analysis/selected_rois.npz")
MIN_SCORE     = 0.70   # minimum template-match score for a triangle label
BG_BOX        = (110, 130, 164, 184)   # static background (no body), used to measure drift
DRIFT_CORRECTION = True  # subtract the background change of each frame before TSR
SHOW_AT       = [2, 5, 10, 20, 40, 70, 95]   # frames after release to display
# motion rejection (main forearm outline as (x, y) points; specific to this data set)
ARM_POLYGON   = [(110, 6), (205, 6), (290, 165), (300, 215), (262, 215), (150, 75)]
MOTION_LIMIT  = 0.22   # mean absolute difference (pixel value) from the reference frame
OUT = Path("Output/tsr_analysis")
COMPARE_ORDERS = [3, 4, 5]   # polynomial orders in the comparison table
SMOOTH_SIGMA   = 1.0         # Gaussian smoothing (pixels), applied equally to every image


# ----------------------------- 0. load ---------------------------------------
def open_envi(name):
    hdr = Path(name + ".hdr").read_text(errors="ignore")
    def get(key, default=None):
        m = re.search(rf"^\s*{key}\s*=\s*(.+?)\s*$", hdr, re.M | re.I)
        return m.group(1) if m else default
    W, H, B = int(get("samples")), int(get("lines")), int(get("bands"))
    code = {"1": "u1", "2": "i2", "4": "f4", "5": "f8", "12": "u2"}[get("data type")]
    order = "<" if get("byte order", "0") == "0" else ">"
    offset = int(get("header offset", "0"))
    assert get("interleave", "bsq").lower() == "bsq", "expected BSQ"
    return np.memmap(name, mode="r", dtype=order + code, offset=offset, shape=(B, H, W))


def otsu(values):
    hist, edges = np.histogram(values, bins=256)
    mid = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    s0 = np.cumsum(hist * mid)
    m0 = s0 / np.maximum(w0, 1)
    m1 = (s0[-1] - s0) / np.maximum(w1, 1)
    return mid[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def skin_mask(img):
    m = img > otsu(img.ravel())
    m = ndimage.binary_opening(m, iterations=2)
    lab, n = ndimage.label(m)
    if n:
        size = ndimage.sum(m, lab, np.arange(1, n + 1))
        m = np.isin(lab, np.flatnonzero(size > 500) + 1)
    return m


# ----------------------------- 1. image registration --------------------------
def warp(img, M):
    """M maps reference coordinates to coordinates in img."""
    return cv2.warpAffine(np.float32(img), np.float32(M), (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def centre_of(box):
    r0, r1, c0, c1 = box
    return np.array([(c0 + c1 - 1) / 2, (r0 + r1 - 1) / 2])      # (x, y)


def match(frame, template, previous, radius=30):
    """Find the label near its previous centre, with sub-pixel accuracy."""
    h, w = frame.shape
    th, tw = template.shape
    x0 = max(int(round(previous[0] - (tw - 1) / 2)) - radius, 0)
    y0 = max(int(round(previous[1] - (th - 1) / 2)) - radius, 0)
    search = frame[y0:min(y0 + th + 2 * radius, h), x0:min(x0 + tw + 2 * radius, w)]
    if search.shape[0] < th or search.shape[1] < tw:
        return previous, 0.0
    res = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (px, py) = cv2.minMaxLoc(res)

    def vertex(a, b, c):                      # peak of the parabola through 3 scores
        d = a - 2 * b + c
        return 0.0 if d >= 0 else float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
    dx = vertex(*res[py, px - 1:px + 2]) if 0 < px < res.shape[1] - 1 else 0.0
    dy = vertex(*res[py - 1:py + 2, px]) if 0 < py < res.shape[0] - 1 else 0.0
    found = np.array([x0 + px + dx + (tw - 1) / 2, y0 + py + dy + (th - 1) / 2])
    return found, float(score)


def rigid(ref_pts, cur_pts):
    """Rotation + translation (no scaling) from reference points to current points."""
    u, v = ref_pts[1] - ref_pts[0], cur_pts[1] - cur_pts[0]
    a = np.arctan2(v[1], v[0]) - np.arctan2(u[1], u[0])
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    t = cur_pts.mean(axis=0) - R @ ref_pts.mean(axis=0)
    return np.column_stack([R, t]), np.linalg.norm(v) / np.linalg.norm(u)


def register_all(data, iref, markers):
    """Track both triangle labels forwards and backwards from the reference frame."""
    ref = np.float32(data[iref])
    templates = [ref[r0:r1, c0:c1] for r0, r1, c0, c1 in markers]
    if min(min(t.shape) for t in templates) < 5:
        raise SystemExit("Label boxes are too small; include some skin around each label.")
    ref_pts = np.array([centre_of(m) for m in markers])
    M = np.tile(np.eye(2, 3), (len(data), 1, 1))
    score = np.zeros((len(data), 2))
    tracked = np.zeros(len(data), bool)
    done = 0
    for order in (range(iref, len(data)), range(iref - 1, -1, -1)):
        previous = ref_pts.copy()
        for i in order:
            img = np.float32(data[i])
            found = [match(img, t, p) for t, p in zip(templates, previous)]
            pts = np.array([f[0] for f in found])
            score[i] = [f[1] for f in found]
            W, scale = rigid(ref_pts, pts)
            if score[i].min() >= MIN_SCORE and 0.9 <= scale <= 1.1:
                M[i], tracked[i], previous = W, True, pts
            done += 1
            if done % 300 == 0:
                print(f"  registered {done}/{len(data)} frames")
    print(f"labels tracked in {tracked.sum()} of {len(data)} frames")
    np.savez(OUT / "warps.npz", M=M, tracked=tracked, score=score, reference=iref)
    return M, tracked, score


def registration_figure(M, tracked, score, iref):
    centre = np.array([160.0, 120.0, 1.0])
    shift = M @ centre - centre[:2]
    angle = np.degrees(np.arctan2(M[:, 1, 0], M[:, 0, 0]))
    shift[~tracked], angle[~tracked] = np.nan, np.nan
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    ax[0].plot(shift[:, 0], label="x"); ax[0].plot(shift[:, 1], label="y")
    ax[0].set(ylabel="shift (pixels)", title=f"Registration by triangle labels, reference frame {iref}")
    ax[0].legend()
    ax[1].plot(angle); ax[1].set(ylabel="rotation (deg)")
    ax[2].plot(score[:, 0], label="label 1"); ax[2].plot(score[:, 1], label="label 2")
    ax[2].axhline(MIN_SCORE, color="k", ls="--")
    ax[2].set(ylabel="match score", xlabel="Frame index"); ax[2].legend()
    fig.tight_layout()
    fig.savefig(OUT / "0_registration.png", dpi=150)
    plt.close(fig)


# ----------------------------- motion rejection -------------------------------
def find_motion(cube):
    """Compare the forearm region of every frame with a reference frame (the one
    that most other frames agree with). A uniform warming offset is removed first.
    Returns (valid flags, difference score, reference index)."""
    H, W = cube.shape[1:]
    yy, xx = np.mgrid[0:H, 0:W]
    inside = MplPath(ARM_POLYGON).contains_points(np.c_[xx.ravel(), yy.ravel()]).reshape(H, W)
    v = cube[:, inside]
    def score(i):
        d = v - v[i]
        return np.mean(np.abs(d - np.median(d, axis=1, keepdims=True)), axis=1)
    ref = max(range(0, len(cube), 5), key=lambda i: (np.sum(score(i) < MOTION_LIMIT),
                                                    -np.median(score(i))))
    sc = score(ref)
    return sc < MOTION_LIMIT, sc, ref


# ----------------------------- 2. TSR ----------------------------------------
def tsr(cube, order, valid=None):
    """cube: (N,H,W) temperatures. t = 1..N frames after release.
    Fit ln T = poly(ln t) per pixel; return reconstruction and derivatives
    d(ln T)/d(ln t) and d2(ln T)/d(ln t)2.  (Changing the time unit only shifts
    ln t, so the derivatives do not depend on the frame rate.)"""
    N, H, W = cube.shape
    x = np.log(np.arange(1, N + 1, dtype=float))
    mid, half = (x[0] + x[-1]) / 2, (x[-1] - x[0]) / 2
    u = (x - mid) / half                       # scaled for numerical stability
    Y = np.log(cube.reshape(N, -1))
    keep = slice(None) if valid is None else valid   # moved frames are not fitted
    coef = P.polyfit(u[keep], Y[keep], order)  # (order+1, H*W)
    def ev(c):
        return P.polyval(u, c).T.reshape(N, H, W)
    rec = ev(coef)
    d1 = ev(P.polyder(coef, 1, axis=0)) / half
    d2 = ev(P.polyder(coef, 2, axis=0)) / half ** 2
    return x, rec, d1, d2


# ----------------------------- 3. contrast -----------------------------------
def cut(a, r):
    return a[..., r[0]:r[1], r[2]:r[3]]


def cnr(stack, rt, rb):
    """|mean_target - mean_ref| / sqrt((var_t + var_r)/2), for every frame.
    Unchanged by gain/offset, so IR and derivative images can be compared."""
    a, b = cut(stack, rt), cut(stack, rb)
    noise = np.sqrt((a.var(axis=(1, 2)) + b.var(axis=(1, 2))) / 2)
    return np.abs(a.mean(axis=(1, 2)) - b.mean(axis=(1, 2))) / np.maximum(noise, 1e-12)   # NaN stays NaN


def compare(cube, ok, rt, rb):
    """CNR of the original IR, TSR reconstruction and derivatives for several
    polynomial orders, without and with the same spatial smoothing."""
    good = np.flatnonzero(ok)
    usable = ok.copy()
    usable[:good[0] + 5] = False             # same rule as the main result:
    usable[good[-1] - 4:] = False            # ignore 5 frames at each end

    def summary(stack, sigma):
        if sigma:
            stack = ndimage.gaussian_filter(stack, sigma=(0, sigma, sigma))
        c = np.where(usable, cnr(stack, rt, rb), np.nan)
        return float(np.nanmedian(c)), float(np.nanmax(c)), int(np.nanargmax(c)) + 1

    rows = []
    for sigma in (0.0, SMOOTH_SIGMA):
        ir = summary(cube, sigma)            # does not depend on the order
        for order in COMPARE_ORDERS:
            _, rec, d1, d2 = tsr(cube, order, ok)
            for name, res in (("Original IR", ir),
                              ("TSR reconstructed", summary(np.exp(rec), sigma)),
                              ("1st derivative", summary(d1, sigma)),
                              ("2nd derivative", summary(d2, sigma))):
                rows.append((sigma, order, name) + res)

    with open(OUT / "comparison.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["smoothing_sigma", "order", "image", "median_CNR", "best_CNR", "best_frame_after_release"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], f"{r[3]:.3f}", f"{r[4]:.3f}", r[5]])
    print("\nsmoothing order  image               median CNR  best CNR (frame)")
    for r in rows:
        print(f"{r[0]:9.1f} {r[1]:5d}  {r[2]:18s} {r[3]:10.2f} {r[4]:9.2f} ({r[5]})")

    names = ["Original IR", "TSR reconstructed", "1st derivative", "2nd derivative"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for a, sigma in zip(ax, (0.0, SMOOTH_SIGMA)):
        for j, order in enumerate(COMPARE_ORDERS):
            vals = [next(r[3] for r in rows if r[:3] == (sigma, order, n)) for n in names]
            bars = a.bar(np.arange(4) + (j - 1) * 0.27, vals, 0.25, label=f"order {order}")
            a.bar_label(bars, fmt="%.1f", fontsize=8)
        a.set_xticks(np.arange(4), ["Original IR", "TSR\nreconstructed", "1st\nderivative", "2nd\nderivative"])
        a.set_title("no smoothing" if not sigma else f"Gaussian smoothing, sigma = {sigma:g} px")
    ax[0].set_ylabel("Median CNR"); ax[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "5_comparison.png", dpi=150)


def pick_boxes(img, mask, names):
    lo, hi = np.percentile(img[mask], [2, 99])
    boxes = []
    for name in names:
        fig, ax = plt.subplots(figsize=(11, 8.5))
        im = ax.imshow(img, cmap="turbo", vmin=lo, vmax=hi)
        fig.colorbar(im, ax=ax, label="Pixel value")
        for r0, r1, c0, c1 in boxes:
            ax.add_patch(plt.Rectangle((c0 - .5, r0 - .5), c1 - c0, r1 - r0, fill=False, ec="white", lw=2))
        ax.set_title(f"Drag a box on {name}, then press Enter")
        sel = RectangleSelector(ax, lambda press, release: None, button=[1], interactive=True)
        def on_key(event, fig=fig, sel=sel):
            x0, x1, y0, y1 = sel.extents
            if event.key == "enter" and x1 > x0 and y1 > y0:
                plt.close(fig)
        fig.canvas.mpl_connect("key_press_event", on_key)
        plt.show()
        x0, x1, y0, y1 = sel.extents
        if not (x1 > x0 and y1 > y0):
            raise SystemExit("No box was drawn. Run again and drag with the left button.")
        H, W = img.shape
        r0, c0 = max(int(y0 + .5), 0), max(int(x0 + .5), 0)
        boxes.append((r0, min(int(y1 + .5) + 1, H), c0, min(int(x1 + .5) + 1, W)))
    return boxes


def get_selection(data):
    """(reference frame, [label 1 box, label 2 box], vessel box, skin box)"""
    own = OUT / "boxes.json"
    if "--reselect" not in sys.argv:
        if own.exists():
            d = json.loads(own.read_text())
            print("using saved boxes:", own)
            return d["reference"], d["markers"], tuple(d["vessel"]), tuple(d["skin"])
        if SAVED.exists():
            z = np.load(SAVED)
            print("using saved boxes:", SAVED)
            box = lambda k: tuple(int(v) for v in z[k])
            return int(z["reference_frame"]), [box("marker_1"), box("marker_2")], box("vessel"), box("skin")
    img = np.array(data[REF_FRAME], dtype=float)
    m1, m2, rt, rb = pick_boxes(img, skin_mask(img),
                                ["TRIANGLE LABEL 1 (with a little skin around it)",
                                 "TRIANGLE LABEL 2 (with a little skin around it)",
                                 "the VESSEL (target)", "SKIN next to the vessel (reference)"])
    return REF_FRAME, [m1, m2], rt, rb


def release_curves(data, M, tracked, rt, rb):
    """Mean of each area over the whole recording (after registration)."""
    vals = np.empty((len(data), 3))
    for i in range(len(data)):
        img = warp(data[i], M[i])
        vals[i] = cut(img, rt).mean(), cut(img, rb).mean(), cut(data[i], BG_BOX).mean()
    for k in (0, 1):                       # bridge frames where tracking failed
        vals[~tracked, k] = np.interp(np.flatnonzero(~tracked), np.flatnonzero(tracked), vals[tracked, k])
    t, b, bg = vals.T
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for a, (y, name) in zip(ax, ((t - bg, "vessel - background"), (b - bg, "skin - background"),
                                 (t - b, "vessel - skin"))):
        a.plot(ndimage.median_filter(y, 15), lw=1)
        a.set(title=name); a.grid(alpha=.3)
        a.axvline(RELEASE_FRAME, color="r", ls="--")
    ax[2].set_xlabel("Frame index  (look for: falling = occlusion, then fast rise = release)")
    fig.tight_layout()
    fig.savefig(OUT / "1_release_detection.png", dpi=150)
    np.savetxt(OUT / "curves.csv", vals, delimiter=",", header="vessel,skin,background", comments="")
    print("Look at the curves (zoom if needed), then CLOSE the window.")
    plt.show()


def limits(stack, mask):
    v = stack[:, mask]
    return np.nanpercentile(v, [1, 99])


def main():
    OUT.mkdir(exist_ok=True)
    data = open_envi(DATA_FILE)
    print("data shape (frames, rows, cols):", data.shape)

    iref, markers, rt, rb = get_selection(data)
    (OUT / "boxes.json").write_text(json.dumps(
        {"reference": iref, "markers": markers, "vessel": rt, "skin": rb}))
    print(f"reference frame {iref}\nlabels {markers}\nvessel {rt}\nskin {rb}")
    print("tracking the two labels through all frames ...")
    M, tracked, score = register_all(data, iref, markers)
    registration_figure(M, tracked, score, iref)

    check = np.float32(data[iref])
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(check, cmap="turbo", vmin=np.percentile(check[skin_mask(check)], 2))
    for box, color in ((markers[0], "white"), (markers[1], "white"), (rt, "lime"), (rb, "cyan")):
        ax.add_patch(plt.Rectangle((box[2], box[0]), box[3] - box[2], box[1] - box[0],
                                   fill=False, ec=color, lw=1.5))
    ax.set_title("white: labels   green: vessel   cyan: skin")
    fig.savefig(OUT / "0_boxes.png", dpi=150); plt.close(fig)

    release_curves(data, M, tracked, rt, rb)
    typed = input(f"Release frame [{RELEASE_FRAME}]: ").strip()
    release = int(typed) if typed else RELEASE_FRAME
    if not 0 <= release < len(data) - N_FRAMES:
        raise SystemExit("Release frame is out of range.")
    first = release + 1
    print(f"cuff release frame = {release}; analysing frames {first}..{first + N_FRAMES - 1}")

    cube = np.array([warp(data[i], M[i]) for i in range(first, first + N_FRAMES)], dtype=float)
    if DRIFT_CORRECTION:
        # the background has no blood flow: its change is camera / room drift.
        # It does not move with the arm, so it is read from the unregistered frames.
        bg = np.array([cut(data[i], BG_BOX).mean() for i in range(first, first + N_FRAMES)])
        cube -= (bg - bg[0])[:, None, None]
        print(f"background change over the window: {bg[-1] - bg[0]:+.3f} "
              f"(min {bg.min() - bg[0]:+.3f}, max {bg.max() - bg[0]:+.3f})")
        plt.figure(figsize=(10, 3))
        plt.plot(np.arange(1, N_FRAMES + 1), bg - bg[0])
        plt.xlabel("Frames after release"); plt.ylabel("Background change")
        plt.tight_layout(); plt.savefig(OUT / "0_background_drift.png", dpi=150)
    cube = np.maximum(cube, 1e-3)              # guard for the logarithm
    ok, sc, iref = find_motion(cube)
    lost = ~tracked[first:first + N_FRAMES]
    if lost.any():
        print("labels lost (frames after release):", (np.flatnonzero(lost) + 1).tolist())
    ok &= ~lost
    mask = skin_mask(cube[iref])
    bad = np.flatnonzero(~ok) + 1
    print(f"reference frame for motion check = {first + iref}")
    print(f"excluded {len(bad)} of {N_FRAMES} frames (frames after release): {bad.tolist()}")
    if ok.sum() < 3 * (ORDER + 1):
        raise SystemExit("Too few stable frames. Check MOTION_LIMIT / ARM_POLYGON.")
    plt.figure(figsize=(10, 3))
    plt.plot(np.arange(1, N_FRAMES + 1), sc)
    plt.plot(bad, sc[~ok], "rx", label="excluded")
    plt.axhline(MOTION_LIMIT, color="r", ls="--")
    plt.xlabel("Frames after release"); plt.ylabel("Difference from reference"); plt.legend()
    plt.tight_layout(); plt.savefig(OUT / "0_motion.png", dpi=150)

    x, rec, d1, d2 = tsr(cube, ORDER, ok)
    np.savez_compressed(OUT / "tsr_results.npz", d1=d1.astype("f4"), d2=d2.astype("f4"),
                        release=release, order=ORDER, valid=ok)
    # fit quality for several orders (to justify ORDER)
    print("\norder  RMSE of ln(T) fit on skin pixels")
    for n in range(3, 8):
        r = tsr(cube, n, ok)[1]
        print(f"  {n}    {np.sqrt(np.mean((r - np.log(cube))[ok][:, mask] ** 2)):.3e}")

    # moved frames are blanked in every image and contrast curve
    raw_cube = cube.copy()
    compare(raw_cube, ok, rt, rb)
    for stack in (cube, rec, d1, d2):
        stack[~ok] = np.nan
    good = np.flatnonzero(ok) + 1
    ks = sorted({int(good[np.argmin(np.abs(good - k))]) for k in SHOW_AT})
    rows = [("Original IR", cube, "inferno"), ("TSR reconstructed", np.exp(rec), "inferno"),
            ("1st derivative", d1, "viridis"), ("2nd derivative", d2, "coolwarm")]
    fig, ax = plt.subplots(len(rows), len(ks), figsize=(2.6 * len(ks) + 1, 9), squeeze=False)
    for i, (name, stack, cmap) in enumerate(rows):
        lo, hi = limits(stack, mask)
        for j, k in enumerate(ks):
            im = ax[i, j].imshow(np.where(mask, stack[k - 1], np.nan), cmap=cmap, vmin=lo, vmax=hi)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(f"+{k} frames")
        ax[i, 0].set_ylabel(name)
        fig.colorbar(im, ax=ax[i].tolist(), fraction=0.012, pad=0.01)
    fig.savefig(OUT / "2_derivative_images.png", dpi=150, bbox_inches="tight")

    # ---------------- contrast ----------------
    stacks = {"Original IR": cube, "1st derivative": d1, "2nd derivative": d2}
    curves = {n: cnr(s, rt, rb) for n, s in stacks.items()}
    with open(OUT / "contrast.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frames_after_release"] + list(curves))
        for i in range(N_FRAMES):
            w.writerow([i + 1] + [f"{c[i]:.4f}" if ok[i] else "excluded" for c in curves.values()])

    # ignore 5 frames at each end of the stable range: derivatives are unreliable there
    usable = ok.copy()
    usable[:good[0] - 1 + 5] = False
    usable[good[-1] - 5:] = False
    print("\nimage            best frame   best CNR   median CNR")
    best = {}
    for n, c in curves.items():
        b = int(np.argmax(np.where(usable, c, -np.inf)))
        best[n] = b
        print(f"{n:16s} {b + 1:6d} {c[b]:12.2f} {np.median(c[usable]):11.2f}")

    fig = plt.figure(figsize=(12, 7))
    for j, (n, s) in enumerate(stacks.items()):
        a = fig.add_subplot(2, 3, j + 1)
        b = best[n]
        lo, hi = limits(s, mask)
        im = a.imshow(np.where(mask, s[b], np.nan), vmin=lo, vmax=hi,
                      cmap="coolwarm" if n == "2nd derivative" else "inferno")
        for r, color in ((rt, "lime"), (rb, "cyan")):
            a.add_patch(plt.Rectangle((r[2], r[0]), r[3] - r[2], r[1] - r[0],
                                      fill=False, ec=color, lw=1.5))
        a.set_title(f"{n}, +{b + 1} frames, CNR={curves[n][b]:.2f}")
        a.axis("off")
        fig.colorbar(im, ax=a, fraction=0.035)
    a = fig.add_subplot(2, 1, 2)
    for n, c in curves.items():
        a.plot(np.arange(1, N_FRAMES + 1), c, label=n)
    a.set(xlabel="Frames after release", ylabel="CNR (target vs reference)")
    a.legend()
    fig.tight_layout()
    fig.savefig(OUT / "3_contrast.png", dpi=150)

    # one-pixel (ROI mean) log-log curve with fit and derivatives
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    for r, label in ((rt, "target"), (rb, "reference")):
        ax[0].plot(x, cut(np.log(cube), r).mean(axis=(1, 2)), ".", ms=3, label=label + " data")
        ax[0].plot(x, cut(rec, r).mean(axis=(1, 2)), label=label + " fit")
        ax[1].plot(x, cut(d1, r).mean(axis=(1, 2)), label=label)
        ax[2].plot(x, cut(d2, r).mean(axis=(1, 2)), label=label)
    for a, title in zip(ax, ["ln T", "1st derivative", "2nd derivative"]):
        a.set(title=title, xlabel="ln t")
        a.legend()
    fig.tight_layout()
    fig.savefig(OUT / "4_loglog_fit.png", dpi=150)
    print("\nDone. See folder:", OUT.resolve())
    plt.show()


if __name__ == "__main__":
    main()
