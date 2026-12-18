"""
Precipitation nowcast for the next two hours: the latest MeteoSwiss PRECIP radar images (RZC, 5 min) are
moved forward along their own motion field (dense optical flow, OpenCV Farnebäck; semi-Lagrangian
extrapolation, the method of pysteps' 'extrapolation' nowcast). Extrapolation keeps each cell's intensity, so it cannot make showers grow or decay; skill drops
quickly beyond an hour, especially over the Alps.
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np

from geo import CITIES, point, wgs84_to_lv95
from ogd import get, r1
from radar import file_time, list_assets, read_odim

LEVELS = [0.1, 0.5, 1, 2, 5, 10, 20, 50, 1e9]
COLORS = ["#d8ecf3", "#a9d6e5", "#6fb7d6", "#3c93c2", "#226ba8", "#1a4b8a", "#8b2f8c", "#e0115f"]


def motion_field(frames: np.ndarray):
    """Mean displacement per time step (pixels) from dense optical flow (OpenCV Farnebäck) on dBR images."""
    import cv2

    R = np.nan_to_num(frames, nan=0.0)
    D = np.where(R >= 0.1, 10 * np.log10(np.maximum(R, 0.1)), -15.0)
    img = np.clip((D + 15) / 45 * 255, 0, 255).astype("uint8")
    flows = [cv2.calcOpticalFlowFarneback(img[k], img[k + 1], None, 0.5, 4, 31, 3, 7, 1.5, 0) for k in range(max(0, len(img) - 4), len(img) - 1)]
    f = np.mean(flows, axis=0)
    # smooth, weighting by where there is rain so that dry areas do not damp the motion of the echoes
    w = cv2.GaussianBlur((R[-1] >= 0.1).astype("float32"), (0, 0), 15) + 1e-3
    for c in (0, 1):
        f[..., c] = cv2.GaussianBlur(f[..., c] * (R[-1] >= 0.1), (0, 0), 15) / w
    return f


def extrapolate(frames: np.ndarray, n_steps: int) -> np.ndarray:
    """frames: (t, y, x) rain rates in mm/h, oldest first. Semi-Lagrangian (backward) advection of the last
    image along a steady motion field; returns (n_steps, y, x)."""
    import cv2

    R = np.nan_to_num(frames, nan=0.0).astype("float32")
    f = motion_field(R)
    ny, nx = R.shape[1:]
    X, Y = np.meshgrid(np.arange(nx, dtype="float32"), np.arange(ny, dtype="float32"))
    out = np.empty((n_steps, ny, nx), "float32")
    for k in range(1, n_steps + 1):
        out[k - 1] = cv2.remap(R[-1], X - k * f[..., 0], Y - k * f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.clip(out, 0, None)


N_STEPS = 72  # 72 x 5 min = 6 h
FRAME_STEPS = list(range(2, 24, 3)) + list(range(29, N_STEPS, 6))  # maps every 15 min to 2 h, then every 30 min to 6 h
POINT_STEPS = list(range(2, N_STEPS, 3))  # point values every 15 min


def point_index(extent, shape, lat, lon):
    e, n = wgs84_to_lv95(lat, lon)
    ny, nx = shape
    i = int((float(e) - extent[0]) / (extent[1] - extent[0]) * nx)
    j = int((extent[3] - float(n)) / (extent[3] - extent[2]) * ny)
    return min(max(j, 0), ny - 1), min(max(i, 0), nx - 1)


def run(site_dir: Path) -> dict:
    from geo import draw_map

    assets = list_assets(days=1)
    rzc = sorted((file_time(k), href) for k, href in assets.items() if k.startswith("RZC") and file_time(k))
    if len(rzc) < 4:
        raise RuntimeError(f"only {len(rzc)} PRECIP images")
    rzc = rzc[-7:]
    fields, extent = [], None
    for _, href in rzc:
        f, extent = read_odim(get(href).content)
        fields.append(f)
    R = np.stack(fields)
    t0 = rzc[-1][0]
    Rf = extrapolate(R, N_STEPS)
    out_dir = site_dir / "nowcast"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for k, (t, _) in enumerate(rzc[-4::1]):
        idx = len(rzc) - 4 + k
        name = f"obs_{k}.png"
        _save(draw_map(np.where(R[idx] > 0, R[idx], np.nan), extent, levels=LEVELS, colors=COLORS, label="mm/h"), out_dir / name)
        frames.append({"t": t.isoformat(), "kind": "obs", "png": f"nowcast/{name}"})
    for m in FRAME_STEPS:
        name = f"fc_{(m + 1) * 5:03d}.png"
        _save(draw_map(np.where(Rf[m] > 0, Rf[m], np.nan), extent, levels=LEVELS, colors=COLORS, label="mm/h"), out_dir / name)
        frames.append({"t": (t0 + timedelta(minutes=5 * (m + 1))).isoformat(), "kind": "fc", "png": f"nowcast/{name}"})
    pts = {}
    for code in CITIES:
        _, _, la, lo, _ = point(code)
        j, i = point_index(extent, R.shape[1:], la, lo)
        win = lambda a: float(np.nanmax(a[max(0, j - 2):j + 3, max(0, i - 2):i + 3]))  # 5 km box
        pts[code] = {"now": r1(win(R[-1])), "fc": [r1(win(Rf[m])) for m in POINT_STEPS]}
    return {"t0": t0.isoformat(), "fc_min": [5 * (m + 1) for m in POINT_STEPS], "frames": frames, "points": pts, "levels": LEVELS, "colors": COLORS}


def _save(data_uri: str, path: Path) -> None:
    import base64

    path.write_bytes(base64.b64decode(data_uri.split(",", 1)[1]))
