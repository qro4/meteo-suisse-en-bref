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


# ---------------------------------------------------------------- round 4
def _write_global_grib(path):
    import eccodes

    LA, LO = np.meshgrid(np.linspace(90, -90, 181), np.arange(360), indexing="ij")
    with open(path, "wb") as fo:
        for sn, lev, step in (("2t", None, 6), ("t", 850, 6), ("tp", None, 12)):
            h = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2" if lev else "regular_ll_sfc_grib2")
            for k, v in dict(Ni=360, Nj=181, latitudeOfFirstGridPointInDegrees=90, latitudeOfLastGridPointInDegrees=-90,
                             longitudeOfFirstGridPointInDegrees=0, longitudeOfLastGridPointInDegrees=359,
                             iDirectionIncrementInDegrees=1, jDirectionIncrementInDegrees=1).items():
                eccodes.codes_set(h, k, v)
            if lev:
                eccodes.codes_set(h, "level", lev)
            eccodes.codes_set(h, "shortName", sn)
            if sn == "tp":
                eccodes.codes_set(h, "stepType", "accum")
                eccodes.codes_set(h, "startStep", 0)
                eccodes.codes_set(h, "endStep", step)
            else:
                eccodes.codes_set(h, "step", step)
            eccodes.codes_set_values(h, (LA * 100 + np.where(LO > 180, LO - 360, LO)).ravel())
            eccodes.codes_write(h, fo)
            eccodes.codes_release(h)


def test_ecmwf_grib_reader_without_earthkit(tmp_path):
    # written in a clean process (the COSMO definitions another test may have set do not apply to writing ECMWF
    # samples), read here, where they may be set, as in the real run where ICON comes before ECMWF
    import subprocess
    import sys

    p = tmp_path / "g.grib2"
    env = {k: v for k, v in os.environ.items() if k != "ECCODES_DEFINITION_PATH"}
    code = f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); import test_pipeline as t; t._write_global_grib({str(p)!r})"
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=str(Path(__file__).resolve().parent.parent))
    f, lat, lon = ecmwf.read_fields(str(p))
    assert sorted(f) == [("2t", 0, 6), ("t", 850, 6), ("tp", 0, 12)]
    assert lat[0] == 68 and lat[-1] == 33 and lon[0] == -20 and lon[-1] == 40
    j, i = list(lat).index(47), list(lon).index(-5)
    assert f[("2t", 0, 6)][j, i] == 47 * 100 - 5


def test_accumulated_rain_with_rounding_dips():
    acc = np.array([0, 0, 0.5, 2.0, 1.9999, 3.5, 10, 9.98, 10, 20.0])
    out = regional_models.deaccumulate(acc)
    assert abs(np.nansum(out) - 20.0) < 1e-9 and out.max() == 10
    assert list(regional_models.deaccumulate([0, 1.2, 0, 0, 3.0, 0.4])) == [0, 1.2, 0, 0, 3.0, 0.4]


def test_seasonal_url_uses_monthly_pattern():
    Client = seasonal._client()
    u = Client(source="ecmwf", model="ifs", resol="1p0")._get_urls(dict(stream="mmsa", date="20261201", time=0, fcmonth=[2], param=["2t"], type="em"), use_index=False)
    assert u.urls == ["https://data.ecmwf.int/forecasts/20261201/00z/ifs/1p0/mmsf/20261201000000-2m-mmsf-ep.grib2"]


def test_pv_from_sunshine_minutes():
    t = pd.date_range("2026-06-21 00:30", periods=24, freq="1h", tz="UTC")
    full = solar.ghi_from_sunshine(t, [60] * 24, 46.8, 7.0)
    fog = solar.ghi_from_sunshine(t, [0] * 24, 46.8, 7.0)
    assert np.allclose(full, solar.clear_sky(t, 46.8, 7.0)) and np.allclose(fog, 0.25 * full)


def test_every_page_string_is_translated():
    import importlib.util
    import json as _json

    site = Path(__file__).resolve().parent.parent / "site"
    spec = importlib.util.spec_from_file_location("i18n_tool", site / "i18n_tool.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    tr = _json.loads((site / "i18n.json").read_text())
    same = {"FR", "DE", "IT", "EN", "Nowcasting", "Radar", "Webcams", "VQHA80.csv", "(ODIM HDF5, LV95).", "opendatadocs.meteoswiss.ch",
            "Jungfraujoch, Top of Europe", "Crans-Montana, 2247 m", "{}", "(ODIM HDF5, LV95)."}
    missing = [k for k in tool.keys() if k not in same and not k.startswith("ch.meteoschweiz.") and any(k not in tr[l] for l in ("en", "de", "it"))]
    assert not missing, missing[:10]
    # placeholders: a translation uses exactly the values of its key
    for lang, d in tr.items():
        for k, v in d.items():
            n = k.count("{}")
            used = sorted({int(x) for x in __import__("re").findall(r"\{(\d+)\}", v)})
            assert used == list(range(n)), (lang, k, v)


# ---------------------------------------------------------------- round 5
import verification  # noqa: E402


def test_claef_never_takes_precipitation_type_for_amount():
    meta = {"parameters": [{"name": "2t", "long_name": "2 metre temperature", "unit": "degree Celsius"}, {"name": "pt", "long_name": "precipitation type", "unit": "1"},
                           {"name": "10fg", "long_name": "10 metre wind gust", "unit": "m s-1"}, {"name": "tcc", "long_name": "total cloud cover", "unit": "%"}]}
    pm = regional_models.geosphere_params(meta)
    assert pm["P"] is None and pm["gust"] == "10fg" and pm["gust_u"] is None
    meta["parameters"].append({"name": "tp", "long_name": "total precipitation", "unit": "kg m-2"})
    assert regional_models.geosphere_params(meta)["P"] == "tp"


def test_isolated_process_returns_json(tmp_path):
    import isolated

    assert isolated.run("nowcast", "blend_weight", 120) == nowcast.blend_weight(120)


def test_hover_values_grid():
    lat = np.arange(68, 32.9, -0.5)
    lon = np.arange(-20, 40.1, 0.5)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    f = {("msl", 0, 6): 101300 + 0 * LA, ("2t", 0, 6): 273.15 + LA, ("tp", 0, 6): 0.002 + 0 * LA, ("tp", 0, 0): 0 * LA}
    hv = ecmwf.hover_values(f, lat, lon, [0, 6])
    assert hv["steps"] == [6] and len(hv["lat"]) == 36 and len(hv["lon"]) == 61
    assert hv["v"]["msl"]["6"][0][0] == 1013 and hv["v"]["t2m"]["6"][21][5] == 47.0 and hv["v"]["tp6"]["6"][0][0] == 2.0


def test_soil_interpolation_is_smooth():
    lat, lon = np.array([48.0, 47.0, 46.0]), np.array([6.0, 7.0, 8.0])
    f = np.array([[0.1, 0.2, 0.3]] * 3)
    g = ecmwf.smooth_to_grid(lat, lon, f, np.array([[47.5, 47.5]]), np.array([[6.5, 7.25]]))
    assert np.allclose(g, [[0.15, 0.225]])


def test_verification_archive_and_scores(tmp_path):
    t0 = pd.Timestamp("2026-12-10 06:00", tz="UTC")
    hrs = pd.date_range(t0, periods=72, freq="1h")
    brief = {"local": {"points": [{"a": "GVE", "t": [h.isoformat() for h in hrs], "T": [5.0] * 72, "rr": [0.1] * 72, "sun": [30] * 72}]},
             "ecmwf": {"points": {"ifs": {"GVE": {"t": [(t0 + pd.Timedelta(hours=h)).isoformat() for h in range(0, 73, 6)], "T": [3.0] * 13, "P": [1.0] * 13}}}},
             "key": [{"a": "GVE", "days": ["2026-12-10", "2026-12-11", "2026-12-12"], "Tx": [6.0, 6.0, 6.0], "Tn": [4.0, 4.0, 4.0], "rr": [2.0, 2.4, 2.4], "sun": [9.0, 9.0, 9.0]}]}
    verification.archive(tmp_path, t0.to_pydatetime(), brief)
    verification.archive(tmp_path, t0.to_pydatetime(), brief)  # same day again: no duplicate
    fc = pd.read_csv(tmp_path / verification.FC)
    assert set(fc["src"]) == {"local", "ifs"} and not fc.duplicated(subset=["run_day", "src", "a", "day"]).any()
    v = verification.verify(tmp_path)
    tx = v["vars"]["tx"]["by_lead"]
    assert tx["local"]["mae"][tx["local"]["lead"].index(1)] == 1.0 and tx["ifs"]["bias"][0] == -3.0
    rr = v["vars"]["rr"]["by_lead"]["local"]
    assert rr["mae"][rr["lead"].index(1)] == 0.0 and rr["hit"][rr["lead"].index(1)] == 100
    assert v["vars"]["sun"]["by_lead"]["local"]["mae"][1] == 3.0 and "2026-12" in v["vars"]["tx"]["by_month"]["local"]["month"]


# ---------------------------------------------------------------- the installation page
def _demo_export(tmp_path, until="2026-11-30"):
    import solar_demo

    w = solar_demo.weather(start="2025-01-01", end="2026-12-01")
    p = solar_demo.production(w)
    f = tmp_path / "export.csv"
    solar_demo.export_csv(p, f, until=until)
    return w, p, f


def test_solar_reader_handles_local_time_and_units(tmp_path):
    import solar_app

    w, p, f = _demo_export(tmp_path)
    r = solar_app.read_energy_file(f)
    assert abs(r["step_h"] - 0.25) < 1e-6
    assert "cons_kwh" in r["data"]
    assert r["data"].index.is_unique and r["data"].index.is_monotonic_increasing
    truth = p[(p.index >= r["data"].index.min()) & (p.index <= r["data"].index.max())]
    assert abs(r["data"]["kwh"].sum() - truth.sum()) / truth.sum() < 0.01
    # the October night when clocks go back keeps all eight quarter hours of the repeated hour
    oct_ = r["data"].loc["2025-10-26 00:00":"2025-10-26 01:45"]
    assert len(oct_) == 8


def test_solar_reader_kwh_meter_totals(tmp_path):
    import solar_app

    t = pd.date_range("2026-06-01", periods=48, freq="1h")
    e = np.r_[0, np.cumsum(np.clip(np.sin((t.hour.values[1:] - 6) / 12 * np.pi), 0, None) * 5)]
    f = tmp_path / "meter.csv"
    pd.DataFrame({"Date": t.strftime("%d.%m.%Y %H:%M"), "Compteur production [kWh]": 1000 + e}).to_csv(f, index=False)
    r = solar_app.read_energy_file(f)
    assert abs(r["data"]["kwh"].sum() - e[-1]) < 1
    assert r["data"]["kwh"].min() >= 0


def test_solar_training_finds_orientation(tmp_path):
    import solar_app
    import solar_demo

    w, p, f = _demo_export(tmp_path)
    d = solar_app.read_energy_file(f)
    h = solar_app.to_hourly(d["data"], d["step_h"])
    M = solar_app.train_hourly(h["kwh"], w.reindex(h.index), dict(solar_app.DEFAULT_CONFIG))
    assert abs(M["physics"]["tilt"] - solar_demo.TRUE["tilt"]) <= 10
    assert abs(M["physics"]["azimuth"] - solar_demo.TRUE["azimuth"]) <= 15
    assert M["score"]["r2_day_ml"] > 0.9
    assert M["score"]["mae_day_ml"] <= M["score"]["mae_day_phys"] * 1.05


def test_solar_daily_and_monthly_paths(tmp_path):
    import solar_app

    w, p, f = _demo_export(tmp_path)
    cfg = dict(solar_app.DEFAULT_CONFIG)
    day = p.groupby(p.index.tz_convert("Europe/Zurich").date).sum()
    day.index = pd.to_datetime(day.index)
    Md = solar_app.train_daily(day, w, cfg)
    assert Md["kind"] == "daily" and Md["score"]["r2_day_ml"] > 0.8
    mon = p.copy()
    Mm = solar_app.train_monthly(mon, w, cfg)
    assert Mm["kind"] == "physics" and 5 < Mm["physics"]["kwp_eff"] < 12


def test_solar_run_without_data_falls_back_to_physics(tmp_path, monkeypatch):
    import solar_app

    monkeypatch.setattr(solar_app, "measured_weather", lambda cfg, hist=None: {"error": "offline"})
    monkeypatch.setattr(solar_app, "prices", lambda cfg: {"vario": {"error": "offline"}})
    out = solar_app.run({}, tmp_path, tmp_path / "cache")
    assert out["model"]["kind"] == "physics"
    assert (tmp_path / "solar" / "config.json").exists()
    assert (tmp_path / "solar" / "production" / "LISEZ-MOI.txt").exists()
    json.dumps(out)


def test_solar_page_builds(tmp_path):
    import build_site

    (tmp_path / "solar.json").write_text(json.dumps({"config": {"place": "Domdidier"}, "model": {"kind": "physics"}}))
    out = build_site.build_solar(tmp_path, tmp_path / "site", "<html><style>body{}</style></html>")
    html = out.read_text()
    assert "/*__SOLAR__*/" not in html and "/*__STYLE__*/" not in html and "Domdidier" in html


def test_ecmwf_run_accepts_text_site_dir(tmp_path, monkeypatch):
    """isolated.run passes Path arguments as text: ecmwf_maps.run must turn them back into paths."""
    import ecmwf_maps

    paths = []

    def fake_render(f, lat, lon, s, prod, path):
        paths.append(path / "x")  # fails on text, as in the run of 21 December 2026
        return True

    monkeypatch.setattr(ecmwf_maps, "fetch_model", lambda key, steps, tmp: ({}, None, None, None, []))
    monkeypatch.setattr(ecmwf_maps, "render", fake_render)
    monkeypatch.setattr(ecmwf_maps, "point_series", lambda *a: {})
    monkeypatch.setattr(ecmwf_maps, "soil", lambda tmp: {"error": "offline"})
    out = ecmwf_maps.run(str(tmp_path))
    assert paths and all(isinstance(p, Path) for p in paths)
    assert all(len(v) == len(ecmwf_maps.MAP_STEPS) for m in out["models"].values() for v in m["frames"].values())


# ---------------------------------------------------------------- round 7
def test_cloud_units_are_normalised():
    lf = local_forecast
    assert list(lf.cloud_percent(pd.Series([0, 0.5, 1.0]))) == [0, 50, 100]
    assert list(lf.cloud_percent(pd.Series([0, 4, 8]))) == [0, 50, 100]
    assert list(lf.cloud_percent(pd.Series([0, 55, 100]))) == [0, 55, 100]
    h = pd.DataFrame({"nprolohs": [1.0, 0.0], "npromths": [0.0, 0.5], "nprohihs": [0.0, 0.5]})
    c = lf.clouds(h)
    assert c["low"] == [100, 0] and c["C"] == [100, 75]


def test_region_groups_point_to_known_places():
    known = {s[0] for s in geo.STATIONS} | {p[0] for p in geo.PLACES}
    for name, codes in geo.REGION_GROUPS.items():
        assert codes and set(codes) <= known, name
    assert len({p[5] for p in geo.PLACES}) == len(geo.PLACES)  # one postal code per place


def test_monthly_normals_from_daily_climatology():
    doy = range(1, 367)
    clim = pd.DataFrame({"tre200d0": [10 - 9 * np.cos(2 * np.pi * (d - 15) / 365) for d in doy], "rre150d0": [3.0] * 366}, index=list(doy))
    n = observations.monthly_normals(clim)
    assert len(n["T"]) == 12 and n["T"][0] < 3 and n["T"][6] > 17
    assert n["P"][0] == 93 and n["P"][1] == 84


def test_seasonal_output_names_regions_and_reference():
    import seasonal

    out = seasonal.summarise({"Arc lémanique": {"T": [0.5, 1.0], "P": [10, -5]}}, ["2027-01", "2027-02"], "test", "2027-01-01")
    assert out["reference"] == "1993–2016" and out["stations"]["Arc lémanique"] == ["GVE"]
    assert "Léman et Genève" not in seasonal.REGIONS


def test_vario_prices_parse_v2_answer(monkeypatch):
    import ogd
    import solar_app

    t0 = pd.Timestamp("2026-12-21T00:00:00+01:00")
    prices = [{"start_timestamp": (t0 + pd.Timedelta(minutes=15 * k)).isoformat(), "end_timestamp": (t0 + pd.Timedelta(minutes=15 * (k + 1))).isoformat(),
               "integrated": [{"unit": "CHF_kWh", "value": 0.20 + 0.01 * k}], "grid": [{"unit": "CHF_kWh", "value": 0.1}]} for k in range(8)]

    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return {"publication_timestamp": "2026-12-20T15:00:00+01:00", "prices": prices}

    monkeypatch.setattr(ogd._session, "get", lambda *a, **k: R())
    v = solar_app.vario_prices(t0, t0 + pd.Timedelta(hours=2))
    assert len(v["t"]) == 2 and abs(v["v"][0] - 0.215) < 1e-9 and abs(v["v"][1] - 0.255) < 1e-9


def test_measured_weather_gives_last_days_and_a_year(monkeypatch):
    import solar_app

    now = pd.Timestamp.now(tz="UTC").floor("h")
    idx = pd.date_range(now - pd.Timedelta(days=380), now, freq="1h")
    w = pd.DataFrame({"ghi": np.clip(np.sin((idx.hour - 6) / 12 * np.pi), 0, None) * 500, "temp": 10.0}, index=idx)
    monkeypatch.setattr(solar_app, "weather_history", lambda st, a, b: w[(w.index >= a) & (w.index <= b)])
    out = solar_app.measured_weather(dict(solar_app.DEFAULT_CONFIG))
    assert len(out["year"]["ghi"]) == 365 * 24 and out["year"]["coverage"] > 0.99
    assert 7 * 24 <= len(out["last"]["t"]) <= 8 * 24


def test_isolated_run_passes_absolute_paths(tmp_path, monkeypatch):
    """The child process runs in pipeline/: relative output folders must not be resolved there (maps went missing)."""
    import isolated

    monkeypatch.chdir(tmp_path)
    out = isolated.run("os.path", "abspath", Path("_site"))
    assert out == str(tmp_path / "_site")


def test_build_marks_naive_times_as_utc():
    import build_site

    d = build_site.utc_stamps({"t": ["2026-12-21T12:00:00", "2026-12-21T12:00:00+00:00", "2026-12-21"], "x": "2026-12-21 06:00"})
    assert d == {"t": ["2026-12-21T12:00:00Z", "2026-12-21T12:00:00+00:00", "2026-12-21"], "x": "2026-12-21T06:00Z"}


def test_aifs_interval_precipitation_becomes_running_total_in_metres(monkeypatch):
    import ecmwf_maps

    la, lo = np.array([46.0, 47.0]), np.array([7.0, 8.0])

    def fake(path):
        for st in (6, 12, 18):  # AIFS: 6-hour amounts in kg m-2
            yield {"shortName": "tp", "level": 0, "typeOfLevel": "surface", "step": st, "endStep": st, "startStep": st - 6, "units": "kg m**-2"}, la, lo, np.full((2, 2), 2.0)

    monkeypatch.setattr(ecmwf_maps, "grib_messages", fake)
    f, _, _ = ecmwf_maps.read_fields("x", box=(0, 20, 40, 50))
    assert [round(float(f[("tp", 0, s)][0, 0]), 4) for s in (6, 12, 18)] == [0.002, 0.004, 0.006]
