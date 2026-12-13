"""Browse, select ROIs, align the complete ENVI sequence, and inspect ΔT.

The user selects an image-registration reference frame, both triangle labels,
a suspected vessel ROI, and nearby skin ROI. No cuff-release time is assumed.
"""
from pathlib import Path
import csv
import re

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Data" / "temp4envi"
OUT = ROOT / "Output" / "vessel_roi_analysis"
SCALE = 2
SMOOTH_FRAMES = 31
MIN_CHANGE_GAP = 30
MIN_MARKER_SCORE = 0.70
MIN_SCALE, MAX_SCALE = 0.90, 1.10


def read_envi(path):
    hdr_path = Path(str(path) + ".hdr")
    text = hdr_path.read_text(encoding="utf-8", errors="ignore")

    def get(key):
        match = re.search(rf"^\s*{re.escape(key)}\s*=\s*(\S+)", text, re.I | re.M)
        if not match:
            raise ValueError(f"Missing '{key}' in {hdr_path}")
        return match.group(1).lower()

    width, height, bands = int(get("samples")), int(get("lines")), int(get("bands"))
    if get("interleave") != "bsq" or get("data type") != "5":
        raise ValueError("This program expects ENVI BSQ data type 5 (float64)")
    dtype = ">f8" if get("byte order") == "1" else "<f8"
    offset = int(get("header offset"))
    expected = offset + width * height * bands * 8
    if Path(path).stat().st_size < expected:
        raise ValueError(f"Data file is shorter than header declares ({expected} bytes)")
    data = np.memmap(path, dtype=dtype, mode="r", offset=offset,
                     shape=(bands, height, width))
    return data, bands, height, width


def display_gray(frame, low, high):
    gray = np.clip((frame - low) / max(high - low, 1e-9), 0, 1)
    return (gray * 255).astype(np.uint8)


def choose_reference(data, n, h, w):
    sample = np.asarray(data[np.linspace(0, n - 1, min(n, 40), dtype=int)])
    low, high = np.percentile(sample, [1, 99])
    title = "Browse full sequence - move slider; press Enter to select reference frame; Esc cancels"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, w * SCALE, h * SCALE + 50)
    cv2.createTrackbar("Frame", title, 0, n - 1, lambda _v: None)
    shown_index = -1
    while True:
        index = cv2.getTrackbarPos("Frame", title)
        if index != shown_index:
            gray = display_gray(np.asarray(data[index]), low, high)
            image = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
            cv2.putText(image, f"Frame {index} / {n-1}", (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(title, cv2.resize(image, (w * SCALE, h * SCALE), interpolation=cv2.INTER_NEAREST))
            shown_index = index
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 10, ord("s")):
            cv2.destroyWindow(title)
            return index, low, high
        if key == 27:
            cv2.destroyAllWindows()
            raise SystemExit("Cancelled by user")


def select_box(image, title):
    x, y, width, height = cv2.selectROI(title, image, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(title)
    if width == 0 or height == 0:
        raise SystemExit(f"No ROI selected for {title}")
    x0, y0 = int(round(x / SCALE)), int(round(y / SCALE))
    x1, y1 = int(round((x + width) / SCALE)), int(round((y + height) / SCALE))
    return (max(0, y0), max(1, y1), max(0, x0), max(1, x1))


def roi_mean(image, valid, box):
    y0, y1, x0, x1 = box
    patch = image[y0:y1, x0:x1]
    mask = valid[y0:y1, x0:x1]
    coverage = float(mask.mean()) if mask.size else 0.0
    values = patch[mask]
    return (float(values.mean()) if values.size and coverage >= .95 else float("nan"), coverage)


def moving_average(values, width):
    values = np.asarray(values, dtype=np.float64)
    if width < 2:
        return values.copy()
    if width % 2 == 0:
        width += 1
    kernel = np.ones(width, dtype=np.float64) / width
    pad = width // 2
    finite = np.isfinite(values)
    padded_values = np.pad(np.where(finite, values, 0.0), (pad, pad), mode="edge")
    padded_valid = np.pad(finite.astype(np.float64), (pad, pad), mode="edge")
    total = np.convolve(padded_values, kernel, mode="valid")
    support = np.convolve(padded_valid, kernel, mode="valid")
    return np.divide(total, support, out=np.full_like(total, np.nan), where=support >= .9)


def change_candidates(delta_smoothed):
    slope = np.abs(np.diff(delta_smoothed, prepend=delta_smoothed[0]))
    order = np.argsort(np.nan_to_num(slope, nan=-np.inf))[::-1]
    selected = []
    for idx in order:
        if not np.isfinite(slope[idx]):
            continue
        if all(abs(int(idx) - old) >= MIN_CHANGE_GAP for old in selected):
            selected.append(int(idx))
        if len(selected) == 10:
            break
    return [(idx, float(slope[idx]), float(delta_smoothed[idx])) for idx in selected]


def marker_template(frame, box):
    y0, y1, x0, x1 = box
    template = np.asarray(frame[y0:y1, x0:x1], dtype=np.float32)
    if min(template.shape) < 5 or float(template.std()) < 1e-6:
        raise ValueError("Marker boxes must include the triangle and its surrounding contrast (at least 5×5 pixels)")
    return template


def match_marker(frame, template, previous_center, radius=30):
    """Track a boxed triangle by normalized cross-correlation near its last position."""
    h, w = frame.shape
    th, tw = template.shape
    cx, cy = previous_center
    x0 = max(0, int(round(cx - tw / 2 - radius)))
    y0 = max(0, int(round(cy - th / 2 - radius)))
    x1 = min(w, int(round(cx + tw / 2 + radius)))
    y1 = min(h, int(round(cy + th / 2 + radius)))
    search = np.asarray(frame[y0:y1, x0:x1], dtype=np.float32)
    if search.shape[0] < th or search.shape[1] < tw:
        return previous_center, float("nan")
    result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(result)
    center = (float(x0 + loc[0] + tw / 2), float(y0 + loc[1] + th / 2))
    return center, float(score)


def two_marker_transform(current, reference):
    """Similarity transform mapping the current marker centers onto reference centers."""
    p1, p2 = np.asarray(current, dtype=np.float64)
    q1, q2 = np.asarray(reference, dtype=np.float64)
    v, u = p2 - p1, q2 - q1
    nv, nu = np.linalg.norm(v), np.linalg.norm(u)
    if nv < 2 or nu < 2:
        raise ValueError("The selected marker centers are too close")
    scale = nu / nv
    angle = np.arctan2(u[1], u[0]) - np.arctan2(v[1], v[0])
    c, s = scale * np.cos(angle), scale * np.sin(angle)
    linear = np.array([[c, -s], [s, c]], dtype=np.float64)
    shift = q1 - linear @ p1
    return np.column_stack((linear, shift)).astype(np.float32), float(scale), float(np.degrees(angle))


def align_and_measure(data, n, h, w, reference_index, marker_boxes, vessel_box, skin_box):
    reference = np.asarray(data[reference_index], dtype=np.float32)
    templates = [marker_template(reference, box) for box in marker_boxes]
    reference_centers = np.asarray([((x0+x1)/2, (y0+y1)/2)
                                    for y0, y1, x0, x1 in marker_boxes], dtype=np.float64)
    positions = np.full((n, 2, 2), np.nan, dtype=np.float64)
    marker_scores = np.full((n, 2), np.nan, dtype=np.float64)
    positions[reference_index] = reference_centers
    marker_scores[reference_index] = 1.0

    # Track both directions from the chosen reference; this covers the full sequence.
    for direction in (-1, 1):
        previous = reference_centers.copy()
        i = reference_index + direction
        while 0 <= i < n:
            frame = np.asarray(data[i], dtype=np.float32)
            found, quality = [], []
            for j, template in enumerate(templates):
                center, confidence = match_marker(frame, template, previous[j])
                found.append(center)
                quality.append(confidence)
            found = np.asarray(found, dtype=np.float64)
            quality = np.asarray(quality, dtype=np.float64)
            acceptable = np.all(np.isfinite(quality)) and np.all(quality >= MIN_MARKER_SCORE)
            if acceptable:
                try:
                    _, candidate_scale, _ = two_marker_transform(found, reference_centers)
                    acceptable = MIN_SCALE <= candidate_scale <= MAX_SCALE
                except ValueError:
                    acceptable = False
            if acceptable:
                positions[i], marker_scores[i] = found, quality
                previous = found
            else:
                # Leave low-confidence frames blank rather than using a different alignment cue.
                positions[i], marker_scores[i] = np.nan, quality
            i += direction

    vessel, skin = np.full(n, np.nan), np.full(n, np.nan)
    vessel_cov, skin_cov = np.zeros(n), np.zeros(n)
    mean_score = np.full(n, np.nan)
    tx, ty, angle_deg, scale_arr = (np.full(n, np.nan) for _ in range(4))
    warps = np.full((n, 2, 3), np.nan, dtype=np.float32)
    for i in range(n):
        if not np.all(np.isfinite(positions[i])):
            if i % 100 == 0 or i == n - 1:
                print(f"Frame {i}: marker tracking failed; measurements left blank")
            continue
        frame = np.asarray(data[i], dtype=np.float32)
        warp, scale, angle = two_marker_transform(positions[i], reference_centers)
        mean_score[i], scale_arr[i], angle_deg[i] = marker_scores[i].mean(), scale, angle
        tx[i], ty[i] = warp[0, 2], warp[1, 2]
        warps[i] = warp
        aligned = cv2.warpAffine(frame, warp, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = cv2.warpAffine(np.ones((h, w), np.uint8), warp, (w, h),
                               flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        vessel[i], vessel_cov[i] = roi_mean(aligned, valid, vessel_box)
        skin[i], skin_cov[i] = roi_mean(aligned, valid, skin_box)
        if i % 100 == 0 or i == n - 1:
            print(f"Aligned {i+1}/{n}")
    return (vessel, skin, vessel_cov, skin_cov, mean_score, tx, ty,
            angle_deg, scale_arr, marker_scores, warps)


def main():
    import argparse

    OUT.mkdir(exist_ok=True)
    data, n, h, w = read_envi(DATA_PATH)
    parser = argparse.ArgumentParser(description="Register all frames using the two triangular arm labels.")
    parser.add_argument("--reuse-selection", action="store_true",
                        help="reuse the saved reference frame and boxes; do not open the selection windows")
    args = parser.parse_args()
    saved_roi_path = OUT / "selected_rois.npz"
    if args.reuse_selection:
        if not saved_roi_path.exists():
            raise FileNotFoundError(f"No saved selection to reuse: {saved_roi_path}")
        saved = np.load(saved_roi_path)
        reference_index = int(saved["reference_frame"])
        marker_a, marker_b = tuple(saved["marker_1"]), tuple(saved["marker_2"])
        vessel_box, skin_box = tuple(saved["vessel"]), tuple(saved["skin"])
        sample = np.asarray(data[np.linspace(0, n - 1, min(n, 40), dtype=int)])
        low, high = np.percentile(sample, [1, 99])
    else:
        reference_index, low, high = choose_reference(data, n, h, w)
    reference = np.asarray(data[reference_index])
    gray = display_gray(reference, low, high)
    if not args.reuse_selection:
        canvas = cv2.resize(cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO),
                            (w * SCALE, h * SCALE), interpolation=cv2.INTER_NEAREST)
        marker_a = select_box(canvas, "Draw a tight box around TRIANGLE LABEL 1; include a little surrounding skin")
        marker_b = select_box(canvas, "Draw a tight box around TRIANGLE LABEL 2; include a little surrounding skin")
        vessel_box = select_box(canvas, "Draw suspected VESSEL ROI; Enter confirms, Esc cancels")
        skin_box = select_box(canvas, "Draw nearby SKIN reference ROI; Enter confirms, Esc cancels")
    marker_boxes = (marker_a, marker_b)
    if not args.reuse_selection:
        np.savez(saved_roi_path, marker_1=np.asarray(marker_a),
                 marker_2=np.asarray(marker_b), vessel=np.asarray(vessel_box),
                 skin=np.asarray(skin_box), reference_frame=np.asarray(reference_index))
    print(f"Registration reference: frame {reference_index}")
    print(f"Triangle label 1 box (rows, cols): {marker_a}")
    print(f"Triangle label 2 box (rows, cols): {marker_b}")
    print(f"Vessel ROI (rows, cols): {vessel_box}")
    print(f"Skin ROI (rows, cols): {skin_box}")
    print("Tracking both triangle labels through every declared ENVI frame...")

    (vessel, skin, vessel_cov, skin_cov, scores, tx, ty, angle, scale,
     marker_scores, warps) = align_and_measure(
        data, n, h, w, reference_index, marker_boxes, vessel_box, skin_box
    )
    np.save(OUT / "registration_warps.npy", warps)
    delta = vessel - skin
    delta_smooth = moving_average(delta, SMOOTH_FRAMES)
    slope = np.gradient(delta_smooth)
    candidates = change_candidates(delta_smooth)

    csv_path = OUT / "aligned_roi_temperature.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "vessel_mean", "skin_mean", "vessel_minus_skin",
                         f"delta_moving_average_{SMOOTH_FRAMES}", "delta_slope_per_frame",
                         "marker_match_score", "label1_match_score", "label2_match_score",
                         "translation_x_px", "translation_y_px", "rotation_deg", "scale",
                         "vessel_valid_fraction", "skin_valid_fraction"])
        writer.writerows(zip(np.arange(n), vessel, skin, delta, delta_smooth, slope,
                             scores, marker_scores[:, 0], marker_scores[:, 1],
                             tx, ty, angle, scale, vessel_cov, skin_cov))
    with (OUT / "candidate_change_frames.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "candidate_frame", "abs_smoothed_delta_change_per_frame",
                         "smoothed_vessel_minus_skin_at_frame"])
        for rank, (idx, magnitude, value) in enumerate(candidates, 1):
            writer.writerow([rank, idx, magnitude, value])

    fig, axes = plt.subplots(4, 1, figsize=(15, 12), sharex=True, constrained_layout=True)
    frames = np.arange(n)
    axes[0].plot(frames, vessel, color="crimson", alpha=.25, linewidth=.6, label="Suspected vessel ROI")
    axes[0].plot(frames, skin, color="royalblue", alpha=.25, linewidth=.6, label="Nearby skin ROI")
    axes[0].set_ylabel("Mean pixel value")
    axes[0].legend(loc="best")
    axes[1].plot(frames, delta, color="0.65", linewidth=.6, label="Raw ΔT")
    axes[1].plot(frames, delta_smooth, color="black", linewidth=1.2,
                 label=f"{SMOOTH_FRAMES}-frame moving average")
    for idx, _, _ in candidates[:5]:
        axes[1].axvline(idx, color="darkorange", alpha=.45, linewidth=.8)
    axes[1].set_ylabel("Vessel − skin")
    axes[1].legend(loc="best")
    axes[2].plot(frames, slope, color="purple", linewidth=.7, label="ΔT change per frame (smoothed)")
    axes[2].axhline(0, color="black", linewidth=.5)
    axes[2].set_ylabel("ΔT slope")
    axes[2].legend(loc="best")
    axes[3].plot(frames, marker_scores[:, 0], color="teal", linewidth=.7, label="Triangle label 1")
    axes[3].plot(frames, marker_scores[:, 1], color="darkorange", linewidth=.7, label="Triangle label 2")
    axes[3].axhline(MIN_MARKER_SCORE, color="black", linestyle="--", linewidth=.6,
                    label="Minimum accepted match score")
    axes[3].set_ylabel("Template match")
    axes[3].set_xlabel("Frame index (full sequence)")
    axes[3].legend(loc="best")
    axes[3].set_xlim(0, n - 1)
    fig.suptitle(f"Full-sequence registered ROI analysis · reference frame {reference_index}")
    fig.savefig(OUT / "full_sequence_delta_temperature.png", dpi=170)
    plt.close(fig)

    # Show ROI boxes on the selected reference for confirmation.
    overlay = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
    draw_boxes = [(box, (255, 255, 0), f"Triangle {k+1}")
                  for k, box in enumerate(marker_boxes)]
    draw_boxes.extend([(vessel_box, (0, 255, 255), "Vessel ROI"),
                       (skin_box, (0, 255, 0), "Skin ROI")])
    for box, color, label in draw_boxes:
        y0, y1, x0, x1 = box
        cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), color, 1)
        cv2.putText(overlay, label, (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    .4, color, 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / "selected_rois.png"), overlay)

    with (OUT / "README.md").open("w", encoding="utf-8") as f:
        f.write(f"""# Full-sequence vessel-to-skin ROI analysis

- Frames analyzed: 0–{n-1} (the entire header-declared sequence).
- Registration reference frame selected by user: {reference_index}.
- Triangle label boxes (row start/end, col start/end): {marker_boxes}.
- Suspected vessel ROI (row start/end, col start/end): {vessel_box}.
- Nearby skin ROI (row start/end, col start/end): {skin_box}.
- Both user-boxed triangle labels are tracked across the full sequence by local template matching. Their two centers define a similarity transform (translation, rotation, and scale) that maps each frame to the selected reference before temperatures are sampled.
- Frames are rejected when either marker match is below {MIN_MARKER_SCORE:.2f} or the two-marker scale is outside {MIN_SCALE:.2f}–{MAX_SCALE:.2f}; rejected measurements and transforms are NaN.
- ΔT is suspected vessel ROI mean minus nearby skin ROI mean. Candidate frames rank large changes in a {SMOOTH_FRAMES}-frame moving average. They are prompts for visual/experimental review, **not automatic cuff-release labels**.

Open `selected_rois.png` to check the two label boxes and both measurement ROIs. `full_sequence_delta_temperature.png` shows the complete temporal trace and both label-match confidence curves. `aligned_roi_temperature.csv` contains ROI temperatures, ΔT, transform values, and match scores for every frame; `candidate_change_frames.csv` lists exploratory change candidates.

`registration_warps.npy` stores the per-frame transforms. The TSR script applies these transforms to the selected 100-frame window.

Run from the homework directory: `.venv\\Scripts\\python.exe select_vessel_rois.py`. To rerun tracking with the saved boxes: `.venv\\Scripts\\python.exe select_vessel_rois.py --reuse-selection`.
""")
    print(f"\nSaved full-sequence measurements in {OUT}")
    print("Highest exploratory ΔT change candidates (frame, change/frame, smoothed ΔT):")
    for item in candidates[:10]:
        print(item)
    print("Check the plot and video at each candidate. No candidate is automatically called cuff release.")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
