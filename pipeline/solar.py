"""
Potential photovoltaic output of a reference installation: 1 kWp, facing south, tilted 30 degrees.

  power(t, ghi, T)   kW per kWp from global horizontal irradiance (W/m2) and air temperature (degC)
  hourly_from_means  spreads interval-mean irradiance (e.g. IFS ssrd over 6 h) over hours with the clear-sky shape
  clear_sky          Haurwitz clear-sky irradiance, for the theoretical maximum

The model: sun position (NOAA), Erbs split into direct and diffuse light, isotropic sky on the tilted plane,
ground albedo 0.2, cell temperature from the NOCT rule (45 degC), -0.37 %/K, and 14 % system losses.
It gives a potential: shading, snow on the panels and soiling are ignored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TILT, AZIMUTH, ALBEDO, LOSSES, GAMMA, NOCT = 30.0, 180.0, 0.2, 0.86, -0.0037, 45.0


def sun(times, lat: float, lon: float):
    """cos(zenith) and azimuth (degrees from north, clockwise) for UTC times."""
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    doy = t.day_of_year.values
    hour = t.hour.values + t.minute.values / 60 + t.second.values / 3600
    g = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)
    decl = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    tst = hour * 60 + eqt + 4 * lon
    ha = np.deg2rad(tst / 4 - 180)
    phi = np.deg2rad(lat)
    cosz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)
    cosz = np.clip(cosz, -1, 1)
    sinz = np.sqrt(1 - cosz ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        caz = (np.sin(phi) * cosz - np.sin(decl)) / (np.cos(phi) * sinz)
    az = np.rad2deg(np.arccos(np.clip(np.nan_to_num(caz), -1, 1)))
    az = np.where(ha > 0, (az + 180) % 360, (540 - az) % 360)
    return cosz, az, doy


def clear_sky(times, lat: float, lon: float) -> np.ndarray:
    cosz, _, _ = sun(times, lat, lon)
    c = np.clip(cosz, 0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(c > 0.01, 1098 * c * np.exp(-0.057 / np.maximum(c, 0.01)), 0.0)
    return g


def plane_of_array(times, ghi, lat: float, lon: float, tilt: float = TILT, azimuth: float = AZIMUTH) -> np.ndarray:
    ghi = np.clip(np.asarray(ghi, float), 0, None)
    cosz, az, doy = sun(times, lat, lon)
    i0 = 1361 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365))
    up = cosz > 0.03
    kt = np.where(up, np.clip(ghi / np.maximum(i0 * cosz, 1), 0, 1), 0)
    fd = np.where(kt <= 0.22, 1 - 0.09 * kt, np.where(kt <= 0.8, 0.9511 - 0.1604 * kt + 4.388 * kt ** 2 - 16.638 * kt ** 3 + 12.336 * kt ** 4, 0.165))
    dhi = ghi * fd
    dni = np.where(up, (ghi - dhi) / np.maximum(cosz, 0.03), 0)
    b = np.deg2rad(tilt)
    sinz = np.sqrt(1 - np.clip(cosz, -1, 1) ** 2)
    cos_aoi = cosz * np.cos(b) + sinz * np.sin(b) * np.cos(np.deg2rad(az - azimuth))
    poa = dni * np.clip(cos_aoi, 0, None) + dhi * (1 + np.cos(b)) / 2 + ghi * ALBEDO * (1 - np.cos(b)) / 2
    return np.where(up, poa, ghi)


def power(times, ghi, temp=None, lat: float = 46.8, lon: float = 7.2) -> np.ndarray:
    """kW per kWp."""
    poa = plane_of_array(times, ghi, lat, lon)
    t = np.full_like(poa, 10.0) if temp is None else np.asarray(temp, float)
    t = np.where(np.isfinite(t), t, 10.0)
    tc = t + poa * (NOCT - 20) / 800
    return np.clip(poa / 1000 * (1 + GAMMA * (tc - 25)) * LOSSES, 0, None)


def hourly_from_means(t_end, mean_w, interval_h: int, lat: float, lon: float):
    """Spread each interval's mean irradiance over its hours in proportion to the clear-sky curve, so the energy
    of the interval is kept. Returns hourly (mid-hour) times and GHI."""
    times, ghi = [], []
    for te, m in zip(pd.to_datetime(t_end, utc=True), mean_w):
        hrs = pd.date_range(te - pd.Timedelta(hours=interval_h) + pd.Timedelta(minutes=30), periods=interval_h, freq="1h")
        cs = clear_sky(hrs, lat, lon)
        if m is None or not np.isfinite(m):
            g = np.full(interval_h, np.nan)
        elif cs.sum() > 0:
            g = cs / cs.sum() * m * interval_h
        else:
            g = np.zeros(interval_h)
        times += list(hrs)
        ghi += list(g)
    return pd.DatetimeIndex(times), np.array(ghi)


def daily_energy(times, kw) -> dict[str, float]:
    """kWh per kWp by local (Swiss) day, from hourly kW values."""
    s = pd.Series(np.asarray(kw, float), index=pd.DatetimeIndex(times).tz_convert("Europe/Zurich"))
    d = s.groupby(s.index.date).sum(min_count=1)
    return {k.isoformat(): (None if not np.isfinite(v) else round(float(v), 2)) for k, v in d.items()}


def series(times, ghi, temp, lat: float, lon: float) -> dict:
    """Hourly kW/kWp, clear-sky kW/kWp and daily kWh/kWp, ready for the page."""
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    kw = power(t, ghi, temp, lat, lon)
    kw_cs = power(t, clear_sky(t, lat, lon), temp, lat, lon)
    r = lambda a: [None if not np.isfinite(v) else round(float(v), 3) for v in a]
    tt = np.full(len(t), np.nan) if temp is None else np.asarray(temp, float)
    return {"t": [x.isoformat() for x in t], "kw": r(kw), "kw_cs": r(kw_cs), "day": daily_energy(t, kw), "day_cs": daily_energy(t, kw_cs),
            "ghi": [None if not np.isfinite(v) else round(float(v)) for v in np.asarray(ghi, float)],
            "temp": [None if not np.isfinite(v) else round(float(v), 1) for v in tt]}


def ghi_from_sunshine(times, sun_min, lat: float, lon: float) -> np.ndarray:
    """Global irradiance from sunshine minutes per hour (Angstrom-Prescott form): clear-sky x (0.25 + 0.75 s).
    The MeteoSwiss local forecast blends models with observations and catches fog and stratus that some
    models miss, so this is the reference curve for low cloud situations."""
    s = np.clip(np.asarray([np.nan if v is None else v for v in sun_min], float) / 60, 0, 1)
    return clear_sky(times, lat, lon) * (0.25 + 0.75 * s)
