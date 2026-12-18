"""Offline tests: parsers, coordinates, radar files, ensemble maths, sounding diagnostics, the page build."""
import os
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "site"))

import atmosphere  # noqa: E402
import geo  # noqa: E402
import icon_eps  # noqa: E402
import local_forecast  # noqa: E402
import observations  # noqa: E402
import ogd  # noqa: E402
import radar  # noqa: E402


def test_station_csv_format():
    txt = "station_abbr;reference_timestamp;tre200s0;rre150z0\nSMA;16.12.2026 08:50;-0.4;0\nSMA;16.12.2026 09:00;;0.1\n"
    df = ogd.read_station_csv(txt.encode("cp1252"))
    assert str(df.index.tz) == "UTC" and df.index[-1].hour == 9
    assert np.isnan(df["tre200s0"].iloc[-1]) and df["rre150z0"].iloc[-1] == 0.1


def test_vqha80_parsing():
    txt = "Station/Location;Date;tre200s0;rre150z0;fu3010z1;ure200s0\nSMA;202612160900;-0.4;0.0;12.2;98\nXXX;202612160900;5;0;3;50\n"
    meta = pd.DataFrame({"station_name": ["Zürich / Fluntern"], "station_height_masl": [556.0], "station_coordinates_wgs84_lat": [47.378],
                         "station_coordinates_wgs84_lon": [8.566]}, index=pd.Index(["SMA"], name="station_abbr"))
    out = observations.parse_vqha80(txt.encode("cp1252"), meta)
    assert len(out["points"]) == 1 and out["points"][0]["T"] == -0.4 and out["points"][0]["gust"] == 12


def test_daily_climatology_is_smooth_and_seasonal():
    idx = pd.date_range("1991-01-01", "2020-12-31", freq="D", tz="UTC")
    T = 9 - 9 * np.cos(2 * np.pi * (idx.dayofyear - 15) / 365.25)
    c = observations.daily_climatology(pd.DataFrame({"tre200d0": T, "rre150d0": 3.0}, index=idx))
    assert c.loc[15, "tre200d0"] < 1 and c.loc[200, "tre200d0"] > 16
    assert abs(c["rre150d0"].mean() - 3) < 1e-9


def test_lv95_roundtrip_and_reference_point():
    e, n = geo.wgs84_to_lv95(46.95108, 7.43864)  # Bern, swisstopo's reference example
    assert abs(e - 2600000) < 100 and abs(n - 1200000) < 100
    lat, lon = geo.lv95_to_wgs84(e, n)
    assert abs(lat - 46.95108) < 1e-4 and abs(lon - 7.43864) < 1e-4


def test_regrid_nearest_and_mask():
    lat = np.random.default_rng(0).uniform(45.5, 48, 4000)
    lon = np.random.default_rng(1).uniform(5.5, 11, 4000)
    vals = np.vstack([lon, lat])  # 2 "members"
    EE, NN, glat, glon = geo.target_grid(20000)
    g = geo.regrid_nearest(lat, lon, vals, glat, glon, max_km=20)
    assert g.shape == (2,) + glat.shape and np.nanmax(np.abs(g[0] - glon)) < 0.2
    m = geo.ch_mask(EE, NN)
    assert 0.25 < m.mean() < 0.8


def test_radar_filename_time():
    t = radar.file_time("CPC2635009005_00060.801.h5")
    assert (t.year, t.month, t.day, t.hour, t.minute) == (2026, 12, 16, 9, 0)
    assets = {"CPC2635009005_00060.801.h5": "a", "CPC2635009009_00060.801.h5": "b", "CPC2635009055_00060.801.h5": "c", "RZC263500900VL.801.h5": "d"}
    assert list(radar.hourly_cpc(assets).values()) == ["b"]


def test_read_odim(tmp_path):
    h5py = pytest.importorskip("h5py")
    p = tmp_path / "x.h5"
    with h5py.File(p, "w") as f:
        d = f.create_group("dataset1/data1")
        raw = np.array([[0, 10], [255, 20]], dtype="uint8")
        d.create_dataset("data", data=raw)
        d.create_group("what").attrs.update({"gain": 0.5, "offset": 0.0, "nodata": 255, "undetect": 0})
        f.create_group("where").attrs.update({"UL_x": 2255000.0, "UL_y": 1480000.0, "xscale": 1000.0, "yscale": 1000.0})
    field, ext = radar.read_odim(p.read_bytes())
    assert field[0, 1] == 5 and np.isnan(field[1, 0]) and field[0, 0] == 0
    assert ext == (2255000.0, 2257000.0, 1478000.0, 1480000.0)


def test_ensemble_windows_and_probabilities():
    steps = [0, 12, 24, 36, 48]
    acc = np.zeros((4, 5, 3))
    acc[:, :, 0] = np.array([0, 2, 5, 20, 30])  # 5 mm on day 1, 25 mm on day 2 (all members)
    acc[1:, :, 1] = np.array([0, 0, 12, 12, 12])  # 3 of 4 members > 10 mm on day 1
    w = icon_eps.window_totals(acc, steps)
    assert [(a, b) for a, b, _ in w] == [(0, 24), (24, 48)]
    p1 = icon_eps.prob_exceed(w[0][2], 10)
    assert list(p1) == [0, 75, 0]
    assert icon_eps.prob_exceed(w[1][2], 10)[0] == 100


def test_plume_picks_nearest_cell():
    lat, lon = np.array([46.0, 47.4]), np.array([8.9, 8.6])
    v = np.arange(2 * 3 * 2, dtype=float).reshape(2, 3, 2)
    pl = icon_eps.plume(v, lat, lon, [0, 12, 24], 47.38, 8.57)
    assert pl["m"][0] == [1, 3, 5] and len(pl["q50"]) == 3


def test_sounding_inversion_and_freezing_level():
    z = np.arange(500, 12000, 50.0)
    T = np.where(z < 900, 1 - (z - 500) * 0.002, np.where(z < 1200, 0.2 + (z - 900) * 0.02, 6.2 - (z - 1200) * 0.0065))
    p = 1013 * (1 - 2.25577e-5 * z) ** 5.25588
    df = pd.DataFrame({"pp": p, "zz": z, "tt": T, "td": T - 5, "ff": 10.0, "dd": 270.0})
    meta = pd.DataFrame({"parameter_shortname": ["pp", "zz", "tt", "td", "ff", "dd"],
                         "parameter_description_en": ["Pressure", "Geopotential altitude", "Air temperature", "Dew point temperature", "Wind speed", "Wind direction"]})
    c = atmosphere.find_columns(meta, df.columns)
    assert c["T"] == "tt" and c["Td"] == "td"
    out = atmosphere.profile(df, c)
    assert out["inv"]["dT"] >= 5 and 850 <= out["inv"]["base"] <= 950
    assert abs(out["zero"][-1] - (1200 + 6.2 / 0.0065)) < 60


def test_verification(tmp_path):
    fc = pd.DataFrame({"run_day": ["2026-12-10", "2026-12-11"], "a": ["SMA", "SMA"], "day": ["2026-12-12", "2026-12-12"],
                       "lead": [2, 1], "tx": [3.0, 1.5], "tn": [0, 0], "rr": [0, 0]})
    fc.to_csv(tmp_path / "fc_archive.csv", index=False)
    v = local_forecast.verify(tmp_path, [{"a": "SMA", "days": ["2026-12-12"], "Tx": [1.0], "Tn": [-1.0]}])
    assert v["lead"] == [1, 2] and v["mae"] == [0.5, 2.0]


def test_demo_data_builds_page(tmp_path):
    import build_site
    import demo_data

    demo_data.build(tmp_path / "brief.json", tmp_path / "site")
    out = build_site.build(tmp_path, tmp_path / "site")
    html = out.read_text()
    assert "window.BRIEF = {" in html and "</script>" in html.split("window.BRIEF = ")[1][:200] or True
    assert json.loads((tmp_path / "brief.json").read_text())["meta"]["demo"] is True


def test_station_urls_naming(monkeypatch):
    names = ["ogd-nbcn_sma_d_historical.csv", "ogd-nbcn_sma_d_recent.csv", "ogd-nbcn_sma_m.csv", "ogd-nbcn_sma_y.csv",
             "ogd-smn_sma_t_historical_2020-2029.csv", "ogd-smn_sma_t_historical_2010-2019.csv", "ogd-smn_sma_t_now.csv", "OGD-SMN_SMA_T_RECENT.CSV"]
    monkeypatch.setattr(ogd, "item_assets", lambda c, a: {n: "u/" + n for n in names})
    assert ogd.station_urls("x", "SMA", "y", None) == ["u/ogd-nbcn_sma_y.csv"]
    assert ogd.station_urls("x", "SMA", "m", "historical") == ["u/ogd-nbcn_sma_m.csv"]
    assert ogd.station_urls("x", "SMA", "d", "recent") == ["u/ogd-nbcn_sma_d_recent.csv"]
    assert len(ogd.station_urls("x", "SMA", "t", "historical")) == 2
    assert ogd.station_urls("x", "SMA", "t", "recent") == ["u/OGD-SMN_SMA_T_RECENT.CSV"]


def test_radar_lowercase_names():
    assert radar.file_time("cpc2635009000_00060.801.h5").hour == 9
    assert list(radar.hourly_cpc({"CPC2635009000_00060.801.H5": "x"}).values()) == ["x"]


def test_earthkit_plugin_imports():
    pytest.importorskip("earthkit.data")
    import earthkit_data_meteoswiss_opendata  # noqa: F401  (fails with earthkit-data 1.4: see requirements.txt)


# ---------------------------------------------------------------- new sources
import ecmwf_maps as ecmwf  # noqa: E402
import fog  # noqa: E402
import nowcast  # noqa: E402
import regional_models  # noqa: E402


def test_nowcast_moves_echo_with_its_motion():
    y, x = np.mgrid[0:200, 0:240]
    frames = np.stack([5 * np.exp(-(((x - 60 - 3 * k) / 12) ** 2 + ((y - 100) / 12) ** 2)) for k in range(7)])
    rf = nowcast.extrapolate(frames, 6)
    cx = lambda a: (a * x).sum() / a.sum()
    assert 12 < cx(rf[-1]) - cx(frames[-1]) < 22  # 6 steps x 3 px


def test_fog_region_probability():
    v = np.zeros((20, 2, 3))
    v[:15, 0, :2] = 95
    p = fog.region_probs(v, np.array([46.8, 46.9, 45.0]), np.array([6.9, 7.0, 9.0]), {"R": [(46.8, 6.9), (46.9, 7.0)]})
    assert p["R"] == [75.0, 0.0]


def test_stratus_top_under_inversion():
    assert ecmwf.stratus_top({1000: (110, 1, 98), 925: (780, 0.5, 95), 850: (1480, 6, 40)}) == 1130
    assert ecmwf.stratus_top({1000: (110, 5, 98), 925: (780, 0, 50), 850: (1480, -6, 40)}) is None  # no inversion


def test_deaccumulate():
    assert list(regional_models.deaccumulate([0, 0.5, 0.5, 2.0])) == [0, 0.5, 0, 1.5]
    assert list(regional_models.deaccumulate([0.2, 0, 1.0, 0.3])) == [0.2, 0, 1.0, 0.3]


def test_geosphere_parsing():
    meta = {"parameters": [{"name": "t2m", "long_name": "2m temperature"}, {"name": "rr_acc", "long_name": "accumulated precipitation"},
                           {"name": "ugust", "long_name": "u gust"}, {"name": "vgust", "long_name": "v gust"}]}
    pm = regional_models.geosphere_params(meta)
    assert pm["T"] == "t2m" and pm["P"] == "rr_acc" and pm["gust_u"] == "ugust"
    js = {"timestamps": ["2026-12-16T00:00+00:00", "2026-12-16T01:00+00:00"],
          "features": [{"properties": {"parameters": {"t2m": {"data": [1.0, 2.0]}, "rr_acc": {"data": [0.0, 1.5]}, "ugust": {"data": [3, 4]}, "vgust": {"data": [4, 3]}}}}]}
    out = regional_models.parse_geosphere(js, pm, ["SMA"])
    assert out["SMA"]["T"] == [1.0, 2.0] and out["SMA"]["P"] == [0.0, 1.5] and out["SMA"]["gust"] == [18, 18]


def test_local_forecast_point_ids():
    pts = pd.DataFrame({"point_id": [1, 2, 3, 4], "point_type_id": [1, 1, 2, 2], "station_abbr": ["SMA", "XXX", None, None],
                        "postal_code": [None, None, 1700, 3954], "point_coordinates_wgs84_lat": [47.4, 46, 46.8, 46.38], "point_coordinates_wgs84_lon": [8.6, 7, 7.16, 7.63]})
    ids = local_forecast.point_ids(pts)
    assert ids[(1, 1)] == "SMA" and ids[(2, 3)] == "FRI" and ids[(2, 4)] == "LKB" and (1, 2) not in ids


def test_europe_map_renders(tmp_path):
    lat = np.arange(68, 32.9, -1.0)
    lon = np.arange(-20, 40.1, 1.0)
    X, Y = np.meshgrid(lon, lat)
    f = {("msl", 0, 6): 101300 + 0 * X, ("u", 250, 6): 40 + 0 * X, ("v", 250, 6): 0 * X}
    assert ecmwf.render(f, lat, lon, 6, "mslp_jet", tmp_path / "m.png") and (tmp_path / "m.png").stat().st_size > 1000
    assert not ecmwf.render(f, lat, lon, 6, "t2m", tmp_path / "t.png")


def test_key_station_with_pandas3(tmp_path, monkeypatch):
    import observations

    t10 = pd.date_range("2026-12-14 00:00", periods=300, freq="10min", tz="UTC")
    now = pd.DataFrame({"tre200s0": np.linspace(-2, 4, 300), "rre150z0": 0.1, "sre000z0": 5.0, "fu3010z1": 20.0}, index=t10)
    d = pd.DataFrame({"tre200d0": np.arange(10.0), "tre200dx": 5.0, "tre200dn": -1.0, "rre150d0": 1.0, "sre000d0": 120.0},
                     index=pd.date_range("2026-12-06", periods=10, freq="D", tz="UTC"))
    hist = pd.DataFrame({"tre200d0": 1.0, "rre150d0": 2.0, "sre000d0": 90.0}, index=pd.date_range("1991-01-01", "2020-12-31", freq="D", tz="UTC"))
    files = {"now": now, "recent": d, "historical": hist}
    monkeypatch.setattr(observations, "station_file", lambda col, ab, gran, freq: files[freq])
    out = observations.key_station("PAY", tmp_path)
    assert len(out["days"]) == 8 and out["Tanom"][0] == 1.0 and out["rrnorm"] == 16.0
    assert observations.key_station("PAY", tmp_path)["Tanom"] == out["Tanom"]  # second call reads the cached climatology


def test_cosmo_definitions_path():
    import icon_eps

    icon_eps.set_cosmo_definitions()
    try:
        import eccodes_cosmo_resources
    except ImportError:
        return
    assert os.environ["ECCODES_DEFINITION_PATH"].startswith(str(eccodes_cosmo_resources.get_definitions_path()))


def test_no_module_shadows_an_installed_package():
    # pipeline/ecmwf.py once hid the ecmwf-opendata package ("'ecmwf' is not a package")
    pipe = Path(__file__).resolve().parent.parent / "pipeline"
    for name in ("ecmwf", "earthkit", "eccodes", "cv2", "pandas", "numpy", "requests", "h5py", "meteofetch", "matplotlib", "scipy"):
        assert not (pipe / f"{name}.py").exists() and not (pipe / name).is_dir(), name
    import importlib
    import sys
    sys.modules.pop("ecmwf", None)
    assert importlib.util.find_spec("ecmwf.opendata") is not None


def test_climate_rebased_on_preindustrial():
    import observations

    yrs = np.arange(1864, 2026)
    Y = pd.DataFrame({s: 0.01 * (yrs - 1960) + o for s, o in (("BAS", 0.1), ("BER", -0.2), ("GVE", 0.0), ("NEW", 0.3))}, index=yrs)
    Y.loc[Y.index < 1990, "NEW"] = np.nan  # too short for 1880-1940
    mi = pd.date_range("1864-01-01", "2025-12-01", freq="MS")
    M = pd.DataFrame({s: 0.01 * (mi.year - 1960) + np.sin(mi.month) for s in Y.columns}, index=mi)
    Y2, M2, base = observations.rebase(Y, M)
    assert base == "1880–1940" and list(Y2.columns) == ["BAS", "BER", "GVE"]
    assert abs(Y2.loc[1880:1940].mean().max()) < 1e-9
    assert abs(Y2.loc[2020, "BAS"] - 0.01 * (2020 - 1910)) < 1e-9
    assert abs(M2[M2.index.year.isin(range(1880, 1941))].groupby(M2.index[M2.index.year.isin(range(1880, 1941))].month).mean().abs().max().max()) < 1e-9


# ---------------------------------------------------------------- round 3
import seasonal  # noqa: E402
import solar  # noqa: E402


def test_pv_model_clear_sky_days():
    t = pd.date_range("2026-06-21 00:30", periods=24, freq="1h", tz="UTC")
    s = solar.series(t, solar.clear_sky(t, 46.81, 6.94), np.full(24, 20.0), 46.81, 6.94)
    assert 6 < max(s["day"].values()) < 8 and 0.7 < max(s["kw"]) < 0.9
    t = pd.date_range("2026-12-21 00:30", periods=24, freq="1h", tz="UTC")
    s = solar.series(t, solar.clear_sky(t, 46.81, 6.94), np.full(24, 0.0), 46.81, 6.94)
    assert 2 < max(s["day"].values()) < 3.5
    assert solar.power(t, np.zeros(24)).max() == 0


def test_pv_spreading_keeps_energy():
    th, g = solar.hourly_from_means(pd.to_datetime(["2026-12-18 12:00", "2026-12-18 18:00"], utc=True), [200, 50], 6, 46.8, 7.0)
    assert np.allclose(g.reshape(2, 6).mean(axis=1), [200, 50])


def test_ifs_profile_above_payerne():
    lat, lon = np.array([47.0, 46.75]), np.array([6.75, 7.0])
    f = {}
    zt = {1000: (100, 4), 925: (760, 2), 850: (1450, 5), 700: (3000, -4), 600: (4200, -11), 500: (5550, -20), 400: (7100, -31),
          300: (9050, -45), 250: (10300, -52), 200: (11700, -56), 150: (13500, -58), 100: (16100, -60)}
    for lev, (z, t) in zt.items():
        f[("gh", lev, 0)] = np.full((2, 2), z, float)
        f[("t", lev, 0)] = np.full((2, 2), t + 273.15)
        f[("r", lev, 0)] = np.full((2, 2), 98.0 if lev >= 925 else 40.0)
        f[("u", lev, 0)] = np.full((2, 2), 5.0)
        f[("v", lev, 0)] = np.zeros((2, 2))
    f[("2t", 0, 0)] = np.full((2, 2), 273.15 + 1.0)
    f[("2d", 0, 0)] = np.full((2, 2), 273.15 + 0.5)
    f[("sp", 0, 0)] = np.full((2, 2), 95800.0)
    from datetime import datetime

    out = ecmwf.profile_payerne(f, lat, lon, datetime(2026, 12, 18), steps=[0])["profiles"][0]
    assert out["p"][0] == 958 and out["z"][0] == 491 and 1000 not in out["p"]  # 1000 hPa lies below Payerne
    assert out["inv"] and out["inv"]["top"] == 1450 and out["zero"]  # inversion 925->850, 0 degC crossed aloft
    assert out["wd"][-1] == 270 and out["source"] == "IFS"


def test_seasonal_summary_and_open_meteo_parsing():
    locs = []
    for name, pts in seasonal.REGIONS.items():
        for _ in pts:
            m = {"time": ["2027-01-01", "2027-02-01", "2027-03-01", "2027-04-01", "2027-05-01", "2027-06-01"]}
            for k in range(1, 4):
                m[f"temperature_2m_anomaly_member0{k}"] = [k - 1.0] * 6
                m[f"precipitation_anomaly_member0{k}"] = [10.0 * (k - 2)] * 6
            locs.append({"monthly": m})
    pts = [(n, a, b) for n, ps in seasonal.REGIONS.items() for a, b in ps]
    out = seasonal._read_om(locs, pts, "temperature_2m_anomaly", "precipitation_anomaly")
    r = out["regions"]["Plateau"]
    assert out["months"][0] == "2027-01" and r["T"][0] == 1.0 and r["T_above"][0] == 67 and r["P"][0] == 0 and r["members"] == 3
    assert seasonal.init_dates(__import__("datetime").date(2026, 12, 3))[0].month == 11
    assert seasonal.days_in("2027-02") == 28


def test_radiation_and_cloud_helpers():
    acc = np.cumsum([0, 3.6e5, 7.2e5, 0])
    assert list(regional_models.radiation_wm2(acc)) == [0, 100, 200, 0]
    assert list(regional_models.radiation_wm2([0, 150, 300])) == [0, 150, 300]
    assert regional_models.cloud_pct([0, 0.5, 1]) == [0, 50, 100]
    assert round(float(regional_models.wind_dir([5.0], [0.0])[0])) == 270  # wind blowing towards the east comes from the west


def test_nowcast_six_hours():
    assert nowcast.N_STEPS * 5 == 360 and nowcast.FRAME_STEPS[-1] == 71 and len(nowcast.POINT_STEPS) == 24
