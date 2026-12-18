"""
Fog and low stratus index by region: the share of ICON-CH2-EPS members (21) with low cloud cover (CLCL)
of at least 85 % at the region's lowland points, every 3 h to 72 h. In the Swiss winter this is mostly
the stratus deck under the inversion ("mer de brouillard"); fog at the ground is the same layer where it
touches the ground. The top of the layer comes from the Payerne radiosounding (measured) and from IFS
(ecmwf_maps.inversion_series).
"""
from __future__ import annotations

import numpy as np

from icon_eps import fetch
from ogd import r1

REGIONS = {
    "Bassin lémanique": [(46.25, 6.13), (46.52, 6.63)],
    "Plateau ouest": [(46.81, 6.94), (46.78, 6.64)],
    "Plateau central": [(46.99, 7.46), (46.81, 7.16)],
    "Plateau est": [(47.38, 8.57), (47.50, 8.72)],
    "Bâle et Rhin": [(47.54, 7.58), (47.56, 8.05)],
    "Valais central": [(46.22, 7.33)],
    "Tessin, plaine de Magadino": [(46.16, 8.88)],
}
THRESH = 85.0


def region_probs(values: np.ndarray, lat, lon, regions=REGIONS, thresh=THRESH) -> dict:
    """values[member, step, cell] low cloud in % (or 0-1); returns {region: [prob % per step]}."""
    from geo import nearest_index

    v = np.asarray(values, float)
    if np.nanmax(v) <= 1.0:
        v = v * 100
    out = {}
    for name, pts in regions.items():
        idx = [nearest_index(lat, lon, la, lo) for la, lo in pts]
        hit = (v[:, :, idx] >= thresh).mean(axis=(0, 2)) * 100
        out[name] = [r1(x, 0) for x in hit]
    return out


def run() -> dict:
    hours = list(range(0, 73, 3))
    v, lat, lon, ref, steps = fetch("ogd-forecasting-icon-ch2", "CLCL", hours)
    return {"ref": ref, "h": steps, "regions": region_probs(v, lat, lon), "members": int(v.shape[0]), "threshold": THRESH}
