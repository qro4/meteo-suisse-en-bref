"""
Synthetic installation for the preview and the tests: a year of Payerne-like weather and the production of a
system with features the model has to discover (orientation, shade at low morning sun, inverter clipping,
snow days). Nothing here is used by the real pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import solar

TRUE = {"tilt": 25, "azimuth": -20, "kwp": 8.6, "inverter_kw": 6.8}


def weather(start="2025-01-01", end="2026-12-17", seed=1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="1h", tz="UTC", inclusive="left")
    tm = idx + pd.Timedelta(minutes=30)
    cs = solar.clear_sky(tm, 46.81, 6.94)
    days = pd.DatetimeIndex(idx.date).unique()
    doy = days.dayofyear.values
    # daily cloudiness with persistence, foggier in winter on the Plateau
    k, x = np.zeros(len(days)), 0.0
    for i, d in enumerate(doy):
        x = 0.7 * x + rng.normal(0, 0.55)
        fog = 0.35 * (np.cos(2 * np.pi * (d - 15) / 365) > 0.55)
        k[i] = np.clip(0.62 + 0.3 * np.tanh(x) - fog * (rng.random() < 0.6), 0.08, 1.0)
    kd = pd.Series(k, index=days).reindex(pd.DatetimeIndex(idx.date)).values
    kh = np.clip(kd + rng.normal(0, 0.12, len(idx)), 0.05, 1.05)
    ghi = cs * kh
    seas = 9 - 9 * np.cos(2 * np.pi * (idx.dayofyear - 20) / 365)
    hl = idx.tz_convert("Europe/Zurich").hour
    temp = seas + 4 * np.sin(2 * np.pi * (hl - 9) / 24) * (0.4 + kd) + rng.normal(0, 1.2, len(idx)) - 2
    sun = np.clip((kh - 0.35) / 0.55, 0, 1) * 60 * (cs > 30)
    return pd.DataFrame({"ghi": np.round(ghi), "temp": np.round(temp, 1), "sun": np.round(sun)}, index=idx)


def production(w: pd.DataFrame, seed=2) -> pd.Series:
    rng = np.random.default_rng(seed)
    tm = w.index + pd.Timedelta(minutes=30)
    poa = solar.plane_of_array(tm, w["ghi"].values, 46.866, 7.006, tilt=TRUE["tilt"], azimuth=180 + TRUE["azimuth"])
    tc = w["temp"].values + poa * 25 / 800
    p = np.clip(poa / 1000 * (1 - 0.0037 * (tc - 25)) * 0.88, 0, None) * TRUE["kwp"]
    cosz, saz, _ = solar.sun(tm, 46.866, 7.006)
    elev = np.degrees(np.arcsin(np.clip(cosz, -1, 1)))
    shade = (saz < 135) & (elev < 16)  # neighbour's roof to the east-south-east
    p = np.where(shade, p * (0.35 + 0.65 * (w["ghi"].values < 120)) * 0.6 + p * 0.4 * (~shade), p)
    p = np.minimum(p, TRUE["inverter_kw"])
    days = pd.Series(w.index.tz_convert("Europe/Zurich").date)
    tmin = w["temp"].groupby(days.values).min()
    snow_days = set(d for d, t in tmin.items() if t < -3 and rng.random() < 0.5)
    p = np.where(days.isin(snow_days).values, p * 0.05, p)
    return pd.Series(np.round(p * (1 + rng.normal(0, 0.03, len(p))), 3).clip(0), index=w.index)


def export_csv(p: pd.Series, path, until="2026-11-30") -> None:
    """Like an inverter portal export: 15-minute energy in Wh, local time, ';' and decimal comma."""
    q = p[p.index < pd.Timestamp(until, tz="UTC")]
    q15 = q.resample("15min").ffill() / 4
    loc = q15.index.tz_convert("Europe/Zurich")
    df = pd.DataFrame({"Date et heure": loc.strftime("%d.%m.%Y %H:%M"), "Production (Wh)": (q15.values * 1000).round(1),
                       "Consommation (Wh)": (q15.values * 0 + 120 + 80 * np.sin(np.arange(len(q15)) / 30) ** 2).round(1)})
    with open(path, "w", encoding="utf-8") as f:
        f.write("Rapport de production\nSite;Domdidier\n\n")
        df.to_csv(f, sep=";", index=False, decimal=",")
