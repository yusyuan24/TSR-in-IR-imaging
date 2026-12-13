""" Turn the ENVI file temp4envi into an MP4. Put next to temp4envi and temp4envi.hdr.
    python -m pip install numpy opencv-python
    python make_video.py
"""
import re
from pathlib import Path

import cv2
import numpy as np

DATA_FILE = "Data/temp4envi"
OUT_FILE  = "Output/temp4envi.mp4"
FPS       = 30       # playback speed (frames of data per second of video)
STEP      = 1        # 1 = every frame
SCALE     = 3        # 320x240 -> 960x720
VMIN, VMAX = None, None   # colour range in pixel values; None = automatic
RELEASE   = 1400     # ASSUMED cuff release frame, shown as a label; None = no label
USE_REGISTRATION = False  # True = use the alignment saved by tsr_analysis.py
WARPS = "tsr_output_reg/warps_ref1850.npz"


def open_envi(path):
    hdr = Path(path + ".hdr").read_text(errors="ignore").lower()
    def get(key):
        m = re.search(rf"^\s*{key}\s*=\s*(\S+)", hdr, re.M)
        if not m:
            raise SystemExit(f"'{key}' not found in header")
        return m.group(1)
    W, H, N = int(get("samples")), int(get("lines")), int(get("bands"))
    if get("interleave") != "bsq" or get("data type") != "5":
        raise SystemExit("expects BSQ, data type 5 (float64)")
    dtype = ">f8" if get("byte order") == "1" else "<f8"
    offset = int(get("header offset"))
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(N, H, W))


def main():
    data = open_envi(DATA_FILE)
    N, H, W = data.shape
    sample = np.asarray(data[::max(N // 100, 1)])
    vmin = VMIN if VMIN is not None else float(np.percentile(sample, 1))
    vmax = VMAX if VMAX is not None else float(np.percentile(sample, 99.5))
    M = np.load(WARPS)["M"] if USE_REGISTRATION else None

    w, h, bar = W * SCALE, H * SCALE, 110
    out = cv2.VideoWriter(OUT_FILE, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w + bar, h))
    if not out.isOpened():
        raise SystemExit("could not open the video writer")

    # colour bar (same range for every frame)
    side = np.zeros((h, bar, 3), np.uint8)
    ramp = np.linspace(255, 0, h - 60).astype(np.uint8)[:, None]
    side[30:h - 30, 15:40] = cv2.applyColorMap(np.repeat(ramp, 25, 1), cv2.COLORMAP_INFERNO)
    for y, v in ((38, vmax), (h // 2, (vmin + vmax) / 2), (h - 30, vmin)):
        cv2.putText(side, f"{v:.1f}", (48, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)

    for i in range(0, N, STEP):
        f = np.float32(data[i])
        if M is not None:
            f = cv2.warpAffine(f, np.float32(M[i]), (W, H),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)
        g = (np.clip((f - vmin) / (vmax - vmin), 0, 1) * 255).astype(np.uint8)
        img = cv2.resize(cv2.applyColorMap(g, cv2.COLORMAP_INFERNO), (w, h),
                         interpolation=cv2.INTER_NEAREST)
        text = f"frame {i}"
        if RELEASE is not None and i >= RELEASE:
            text += f"   after release (assumed {RELEASE})"
        for colour, t in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            cv2.putText(img, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, t, cv2.LINE_AA)
        out.write(np.hstack([img, side]))
        if i % 300 == 0:
            print(f"{i}/{N}")
    out.release()
    print("saved", OUT_FILE)


if __name__ == "__main__":
    main()
