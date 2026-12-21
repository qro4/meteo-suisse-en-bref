"""
Stations, Swiss coordinates and map drawing.

Maps are drawn in Swiss LV95 (EPSG:2056), the grid of the radar products, with borders and lakes
from Natural Earth (public domain) converted with swisstopo's approximate formulas (about 1 m).
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np

GEO = json.loads((Path(__file__).resolve().parent.parent / "geo" / "borders.json").read_text())

# Key SwissMetNet stations (all are also Swiss NBCN climate stations with homogeneous series).
STATIONS = [
    # abbr, name, lat, lon, alt, region
    ("GVE", "Genève", 46.248, 6.128, 411, "Plateau ouest"),
    ("PAY", "Payerne", 46.811, 6.943, 490, "Plateau ouest"),
    ("NEU", "Neuchâtel", 47.000, 6.953, 485, "Jura"),
    ("BER", "Berne", 46.991, 7.464, 553, "Plateau"),
    ("BAS", "Bâle", 47.541, 7.584, 316, "Nord"),
    ("LUZ", "Lucerne", 47.036, 8.301, 454, "Plateau"),
    ("SMA", "Zurich", 47.378, 8.566, 556, "Plateau est"),
    ("SIO", "Sion", 46.219, 7.330, 482, "Valais"),
    ("CHU", "Coire", 46.870, 9.531, 556, "Grisons"),
    ("LUG", "Lugano", 46.004, 8.960, 273, "Sud des Alpes"),
    ("OTL", "Locarno", 46.173, 8.788, 367, "Sud des Alpes"),
    ("DAV", "Davos", 46.813, 9.844, 1594, "Alpes"),
    ("SAM", "Samedan", 46.526, 9.879, 1708, "Engadine"),
    ("SAE", "Säntis", 47.249, 9.343, 2502, "Sommet"),
    ("JUN", "Jungfraujoch", 46.548, 7.985, 3571, "Sommet"),
]
# Towns without a SwissMetNet station: local forecasts by postal code (point_type_id = 2)
PLACES = [
    # code, name, lat, lon, alt, postal code
    ("FRI", "Fribourg", 46.806, 7.161, 630, 1700),
    ("DOM", "Domdidier", 46.866, 7.006, 442, 1564),
    ("LKB", "Leukerbad", 46.379, 7.627, 1411, 3954),
    ("CRM", "Crans-Montana", 46.311, 7.480, 1500, 3963),
    # more localities for the regional tables (local forecasts only)
    ("LSN", "Lausanne", 46.520, 6.633, 495, 1003), ("NYO", "Nyon", 46.383, 6.239, 410, 1260),
    ("MOR", "Morges", 46.511, 6.498, 375, 1110), ("VEV", "Vevey", 46.463, 6.843, 385, 1800),
    ("MTX", "Montreux", 46.433, 6.911, 395, 1820), ("AIG", "Aigle", 46.318, 6.968, 417, 1860),
    ("YVE", "Yverdon-les-Bains", 46.778, 6.641, 435, 1400), ("BUL", "Bulle", 46.619, 7.057, 770, 1630),
    ("CDF", "La Chaux-de-Fonds", 47.104, 6.826, 1000, 2300), ("DEL", "Delémont", 47.365, 7.344, 435, 2800),
    ("BIE", "Bienne", 47.137, 7.247, 435, 2502), ("SEN", "Le Sentier", 46.607, 6.231, 1020, 1347),
    ("MAR", "Martigny", 46.103, 7.072, 470, 1920), ("MTH", "Monthey", 46.255, 6.954, 420, 1870),
    ("SIE", "Sierre", 46.292, 7.535, 535, 3960), ("VSP", "Viège", 46.294, 7.881, 650, 3930),
    ("ZER", "Zermatt", 46.020, 7.749, 1610, 3920), ("VER", "Verbier", 46.096, 7.228, 1500, 1936),
    ("CDX", "Château-d'Œx", 46.475, 7.130, 960, 1660), ("GST", "Gstaad", 46.475, 7.286, 1050, 3780),
    ("THU", "Thoune", 46.758, 7.628, 560, 3600), ("INT", "Interlaken", 46.686, 7.863, 570, 3800),
    ("SOL", "Soleure", 47.208, 7.537, 435, 4500), ("AAR", "Aarau", 47.392, 8.044, 385, 5000),
    ("WIN", "Winterthour", 47.500, 8.724, 440, 8400), ("STG", "Saint-Gall", 47.424, 9.377, 670, 9000),
    ("SHA", "Schaffhouse", 47.697, 8.634, 405, 8200), ("SMZ", "Saint-Moritz", 46.498, 9.839, 1820, 7500),
    ("BEL", "Bellinzone", 46.195, 9.024, 240, 6500),
]
# Regions of the forecast table's second tab: the localities of each region, west to east
REGION_GROUPS = {
    "Arc lémanique": ["GVE", "NYO", "MOR", "LSN", "VEV", "MTX", "AIG"],
    "Nord vaudois et Fribourg": ["YVE", "PAY", "DOM", "FRI", "BUL"],
    "Jura et Trois-Lacs": ["SEN", "NEU", "CDF", "BIE", "DEL"],
    "Valais": ["MTH", "MAR", "VER", "SIO", "CRM", "SIE", "LKB", "VSP", "ZER"],
    "Alpes et Préalpes": ["CDX", "GST", "THU", "INT", "JUN"],
    "Plateau alémanique et Nord": ["BER", "SOL", "BAS", "AAR", "LUZ", "SMA", "WIN", "SHA", "STG", "SAE"],
    "Grisons et Tessin": ["CHU", "DAV", "SAM", "SMZ", "OTL", "BEL", "LUG"],
}
# Forecast points, in the order of the page's tables
CITIES = ["GVE", "PAY", "DOM", "NEU", "FRI", "BER", "BAS", "SMA", "LUZ", "SIO", "CRM", "LKB", "CHU", "LUG", "DAV"]


def point(code: str):
    """(code, name, lat, lon, alt) for a station or a place."""
    for s in STATIONS:
        if s[0] == code:
            return s[:5]
    for s in PLACES:
        if s[0] == code:
            return s[:5]
    raise KeyError(code)


EUROPE = json.loads((Path(__file__).resolve().parent.parent / "geo" / "europe.json").read_text())


def wgs84_to_lv95(lat, lon):
    """swisstopo approximate formulas; inputs in degrees, outputs E, N in metres."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    p = (lat * 3600 - 169028.66) / 10000
    l = (lon * 3600 - 26782.5) / 10000
    E = 2600072.37 + 211455.93 * l - 10938.51 * l * p - 0.36 * l * p**2 - 44.54 * l**3
    N = 1200147.07 + 308807.95 * p + 3745.25 * l**2 + 76.63 * p**2 - 194.56 * l**2 * p + 119.79 * p**3
    return E, N


def lv95_to_wgs84(E, N):
    y = (np.asarray(E, float) - 2600000) / 1e6
    x = (np.asarray(N, float) - 1200000) / 1e6
    lon = 2.6779094 + 4.728982 * y + 0.791484 * y * x + 0.1306 * y * x**2 - 0.0436 * y**3
    lat = 16.9023892 + 3.238272 * x - 0.270978 * y**2 - 0.002528 * x**2 - 0.0447 * y**2 * x - 0.0140 * x**3
    return lat * 100 / 36, lon * 100 / 36


# Display window (LV95), a little larger than Switzerland
WIN = (2480000, 2840000, 1070000, 1300000)


def target_grid(step: float = 2000.0):
    """Regular LV95 grid over WIN (cell centres), with its lat/lon."""
    e = np.arange(WIN[0] + step / 2, WIN[1], step)
    n = np.arange(WIN[3] - step / 2, WIN[2], -step)
    EE, NN = np.meshgrid(e, n)
    lat, lon = lv95_to_wgs84(EE, NN)
    return EE, NN, lat, lon


def regrid_nearest(src_lat, src_lon, values, lat, lon, max_km: float = 5.0):
    """Nearest-neighbour from an unstructured grid (ICON) to target lat/lon. values: (..., ncell)."""
    from scipy.spatial import cKDTree

    c = np.cos(np.deg2rad(46.8))
    tree = cKDTree(np.c_[np.asarray(src_lon).ravel() * c, np.asarray(src_lat).ravel()])
    d, idx = tree.query(np.c_[np.asarray(lon).ravel() * c, np.asarray(lat).ravel()])
    out = np.asarray(values)[..., idx].astype(float)
    out[..., d * 111.0 > max_km] = np.nan
    return out.reshape(np.asarray(values).shape[:-1] + np.shape(lat))


def nearest_index(src_lat, src_lon, lat, lon) -> int:
    c = np.cos(np.deg2rad(lat))
    d2 = ((np.asarray(src_lon) - lon) * c) ** 2 + (np.asarray(src_lat) - lat) ** 2
    return int(np.nanargmin(d2))


def ch_mask(EE, NN):
    """True inside Switzerland."""
    from matplotlib.path import Path as MPath

    m = np.zeros(EE.shape, bool)
    for b in GEO["borders"]:
        if b["c"] != "CHE":
            continue
        r = np.array(b["r"])
        e, n = wgs84_to_lv95(r[:, 1], r[:, 0])
        m |= MPath(np.c_[e, n]).contains_points(np.c_[EE.ravel(), NN.ravel()]).reshape(EE.shape)
    return m


def draw_map(field, extent, *, levels, colors, label: str, under=None, mask_outside=False, points=None, dpi=110) -> str:
    """Render a 2D LV95 field (rows north->south) as a PNG data URI with borders, lakes and cities.

    extent: (E0, E1, N0, N1) of the field's outer edges. levels: n+1 bounds for n colors.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    fig = plt.figure(figsize=(7.2, 4.6), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(WIN[0], WIN[1])
    ax.set_ylim(WIN[2], WIN[3])
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_alpha(0)
    if field is not None:
        f = np.ma.masked_invalid(np.asarray(field, float))
        f = np.ma.masked_less(f, levels[0])
        if mask_outside:  # only inside Switzerland, the field's grid being the 2 km target grid over WIN
            ny, nx = f.shape
            e = np.linspace(extent[0], extent[1], nx, endpoint=False) + (extent[1] - extent[0]) / nx / 2
            n = np.linspace(extent[3], extent[2], ny, endpoint=False) - (extent[3] - extent[2]) / ny / 2
            EE, NN = np.meshgrid(e, n)
            f = np.ma.masked_where(~ch_mask(EE, NN), f)
        cmap = ListedColormap(colors)
        if under:
            cmap.set_under(under)
        ax.imshow(f, extent=extent, origin="upper", cmap=cmap, norm=BoundaryNorm(levels, cmap.N), interpolation="nearest", zorder=1)
    for b in GEO["borders"]:
        r = np.array(b["r"])
        e, n = wgs84_to_lv95(r[:, 1], r[:, 0])
        ax.plot(e, n, color="#2b2b2b" if b["c"] == "CHE" else "#9a9a9a", lw=1.3 if b["c"] == "CHE" else 0.6, zorder=3)
    for lk in GEO["lakes"]:
        r = np.array(lk["r"])
        e, n = wgs84_to_lv95(r[:, 1], r[:, 0])
        ax.fill(e, n, color="#c9dbe6", lw=0, zorder=2)
    for ab, name, lat, lon, *_ in STATIONS:
        if points is not None and ab not in points:
            continue
        e, n = wgs84_to_lv95(lat, lon)
        ax.plot(e, n, "o", ms=2.6, color="#111", zorder=4)
        ax.annotate(name, (e, n), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color="#111", zorder=5,
                    path_effects=[__import__("matplotlib.patheffects", fromlist=["x"]).withStroke(linewidth=2.4, foreground="white")])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# Colour scales (shared by the page legends)
PRECIP_LEVELS = [0.1, 1, 2, 5, 10, 20, 30, 50, 80, 120, 1e9]
PRECIP_COLORS = ["#d8ecf3", "#a9d6e5", "#6fb7d6", "#3c93c2", "#226ba8", "#1a4b8a", "#5b3a8e", "#8b2f8c", "#b8237a", "#e0115f"]
PROB_LEVELS = [5, 20, 40, 60, 80, 95, 100.1]
PROB_COLORS = ["#e3eef7", "#b6d3ea", "#7fb1da", "#4a88c2", "#245e9e", "#11346b"]
