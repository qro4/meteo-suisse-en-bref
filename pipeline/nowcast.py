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
BLEND_END_MIN = 240  # extrapolation weight falls to 0 at 4 h


def blend_weight(lead_min: float) -> float:
    """Weight of the radar extrapolation against ICON-CH1: 1 at 0 min, 0.65 at 1 h, 0.35 at 2 h, 0 from 4 h."""
    return float(np.clip(1 - lead_min / BLEND_END_MIN, 0, 1) ** 1.5)


def icon_rates(extent, shape, times):
    """ICON-CH1 control-run precipitation rate (mm/h) on the radar grid at each time in `times` (UTC datetimes).
    Hourly accumulations are turned into mean rates and interpolated in time between hour midpoints."""
    import pandas as pd

    from geo import lv95_to_wgs84, regrid_nearest
    from icon_eps import fetch

    hours = list(range(0, 13))
    P, lat, lon, ref, steps = fetch("ogd-forecasting-icon-ch1", "TOT_PREC", hours, members="control")
    acc = P[0]  # (step, cell)
    rate = np.clip(np.diff(acc, axis=0), 0, None)  # mm per hour over (h-1, h]
    ref_t = pd.Timestamp(ref.replace("Z", "")).tz_localize("UTC")
    mids = np.array([(ref_t + pd.Timedelta(hours=h - 0.5)).value for h in steps[1:]], float)
    # radar grid at 2 km, then repeated to 1 km
    ny, nx = shape
    e = extent[0] + (np.arange(0, nx, 2) + 1) * (extent[1] - extent[0]) / nx
    n = extent[3] - (np.arange(0, ny, 2) + 1) * (extent[3] - extent[2]) / ny
    EE, NN = np.meshgrid(e, n)
    la, lo = lv95_to_wgs84(EE, NN)
    g = regrid_nearest(lat, lon, rate, la, lo, max_km=3)  # (hour, y2, x2)
    out = []
    for t in times:
        tv = pd.Timestamp(t).tz_convert("UTC").value if pd.Timestamp(t).tzinfo else pd.Timestamp(t).tz_localize("UTC").value
        k = int(np.clip(np.searchsorted(mids, tv) - 1, 0, len(mids) - 2))
        w = float(np.clip((tv - mids[k]) / (mids[k + 1] - mids[k]), 0, 1))
        f = g[k] * (1 - w) + g[k + 1] * w
        out.append(np.repeat(np.repeat(f, 2, axis=0), 2, axis=1)[:ny, :nx])
    return np.stack(out), ref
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
    blend = None
    try:  # blend with ICON-CH1: the extrapolation alone cannot make showers grow, start or die
        times = [t0 + timedelta(minutes=5 * (m + 1)) for m in range(N_STEPS)]
        N, ref = icon_rates(extent, R.shape[1:], times)
        for m in range(N_STEPS):
            w = blend_weight(5 * (m + 1))
            Rf[m] = w * np.nan_to_num(Rf[m]) + (1 - w) * np.nan_to_num(N[m])
        blend = {"model": "ICON-CH1-EPS (contrôle)", "ref": ref, "end_min": BLEND_END_MIN}
    except Exception as e:
        print(f"nowcast: no ICON-CH1 blend ({type(e).__name__}: {str(e)[:160]})")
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
    return {"t0": t0.isoformat(), "fc_min": [5 * (m + 1) for m in POINT_STEPS], "frames": frames, "points": pts, "levels": LEVELS, "colors": COLORS,
            "blend": blend, "weights": [r1(blend_weight(5 * (m + 1)), 2) for m in POINT_STEPS] if blend else None}


def _save(data_uri: str, path: Path) -> None:
    import base64

    path.write_bytes(base64.b64decode(data_uri.split(",", 1)[1]))
