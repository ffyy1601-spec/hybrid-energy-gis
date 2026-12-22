import base64
import io
import json
import os
import numpy as np
import rasterio
from rasterio.windows import from_bounds as window_from_bounds
from rasterio.transform import xy as transform_xy, from_bounds as transform_from_bounds
from rasterio.warp import reproject, Resampling
from flask import Flask, jsonify, render_template, request
import matplotlib
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

# GUI olmayan arka plan kullanımı için Agg backend
matplotlib.use("Agg")

app = Flask(__name__, template_folder=".")

SOLAR_TIF = "mugla_solar.tif"
WIND_TIF = "mugla_wind.tif"
DEM_TIF = "mugla_dem.tif"
SLOPE_TIF = "mugla_slope.tif"
ERA5_JSON = "mugla_era5_timeseries.json"

# Mavi -> Yeşil -> Sarı -> Kırmızı CBS Uygunluk (Suitability) Renk Haritası
SUITABILITY_CMAP = LinearSegmentedColormap.from_list(
    "gis_suitability",
    [
        (0.00, "#2b83ba"),  # Mavi (Düşük)
        (0.35, "#abdda4"),  # Açık Yeşil
        (0.55, "#41ab5d"),  # Yeşil (Orta)
        (0.75, "#fdae61"),  # Sarı / Turuncu (Yüksek)
        (1.00, "#d7191c"),  # Kırmızı (Çok Yüksek / Optimal)
    ],
)


def load_datasets():
    """Muğla güneş ve rüzgar raster verilerini belleğe yükler."""
    if not os.path.exists(SOLAR_TIF) or not os.path.exists(WIND_TIF):
        import preprocess_mugla
        preprocess_mugla.main()

    with rasterio.open(SOLAR_TIF) as src_solar:
        solar_data = src_solar.read(1).astype(np.float32)
        transform = src_solar.transform
        bounds = src_solar.bounds
        crs = str(src_solar.crs)
        nodata_s = src_solar.nodata
        if nodata_s is not None and not np.isnan(nodata_s):
            solar_data[np.isclose(solar_data, nodata_s)] = np.nan
        solar_data[solar_data <= 0] = np.nan

    with rasterio.open(WIND_TIF) as src_wind:
        wind_data = src_wind.read(1).astype(np.float32)
        nodata_w = src_wind.nodata
        if nodata_w is not None and not np.isnan(nodata_w):
            wind_data[np.isclose(wind_data, nodata_w)] = np.nan
        wind_data[wind_data <= 0] = np.nan

    # Deniz/su yüzeylerindeki NoData veya NaN değerlerini filtrele
    invalid_mask = np.isnan(solar_data) | np.isnan(wind_data)
    solar_data[invalid_mask] = np.nan
    wind_data[invalid_mask] = np.nan

    dem_data = None
    slope_data = None
    if os.path.exists(DEM_TIF) and os.path.exists(SLOPE_TIF):
        with rasterio.open(DEM_TIF) as src_dem, rasterio.open(SLOPE_TIF) as src_slp:
            dem_data = src_dem.read(1).astype(np.float32)
            slope_data = src_slp.read(1).astype(np.float32)
            dem_data[invalid_mask] = np.nan
            slope_data[invalid_mask] = np.nan

    s_min, s_max = float(np.nanmin(solar_data)), float(np.nanmax(solar_data))
    w_min, w_max = float(np.nanmin(wind_data)), float(np.nanmax(wind_data))

    return {
        "solar": solar_data,
        "wind": wind_data,
        "dem": dem_data,
        "slope": slope_data,
        "transform": transform,
        "bounds": bounds,
        "crs": crs,
        "shape": solar_data.shape,
        "global_stats": {
            "solar_min": s_min,
            "solar_max": s_max,
            "wind_min": w_min,
            "wind_max": w_max,
            "slope_mean_deg": round(float(np.nanmean(slope_data)), 2) if slope_data is not None else None,
            "elev_mean_m": round(float(np.nanmean(dem_data)), 1) if dem_data is not None else None,
        },
    }


def load_era5():
    """Ön işlenmiş ERA5 zaman serisi JSON dosyasını belleğe yükler."""
    if os.path.exists(ERA5_JSON):
        with open(ERA5_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


DATA = load_datasets()
ERA5_DATA = load_era5()
ERA5_MONTHLY_GRIDS = {}
ERA5_COMP_GRID = None


def get_era5_comp_grid():
    """
    ERA5 88 hücresindeki günlük Pearson r değerinden Tamamlayıcılık matrisini
    Comp = (1 - r) / 2 [0, 1] hesaplar ve bilinear enterpolasyonla 560x920
    Muğla kara ızgarasına hizalayıp önbelleğe alır.
    """
    global ERA5_COMP_GRID
    if ERA5_COMP_GRID is not None:
        return ERA5_COMP_GRID
    if ERA5_DATA is None:
        return None

    lats = ERA5_DATA["lats"]
    lons = ERA5_DATA["lons"]
    n_lat, n_lon = len(lats), len(lons)

    comp_coarse = np.full((n_lat, n_lon), 0.5, dtype=np.float32)
    for i in range(n_lat):
        for j in range(n_lon):
            r_val = float(ERA5_DATA["cells"][f"{i}_{j}"]["summary"]["corr_daily"])
            comp_coarse[i, j] = np.clip((1.0 - r_val) / 2.0, 0.0, 1.0)

    step_lat = abs(lats[1] - lats[0]) if n_lat > 1 else 0.25
    step_lon = abs(lons[1] - lons[0]) if n_lon > 1 else 0.25
    src_transform = transform_from_bounds(
        min(lons) - step_lon / 2.0,
        min(lats) - step_lat / 2.0,
        max(lons) + step_lon / 2.0,
        max(lats) + step_lat / 2.0,
        n_lon,
        n_lat,
    )

    h, w = DATA["shape"]
    comp_fine = np.full((h, w), 0.5, dtype=np.float32)
    reproject(
        source=comp_coarse,
        destination=comp_fine,
        src_transform=src_transform,
        src_crs="EPSG:4326",
        dst_transform=DATA["transform"],
        dst_crs="EPSG:4326",
        resampling=Resampling.bilinear,
    )
    sea_mask = np.isnan(DATA["solar"]) | np.isnan(DATA["wind"])
    comp_fine[sea_mask] = np.nan
    ERA5_COMP_GRID = np.where(np.isnan(comp_fine), np.nan, np.clip(comp_fine, 0.0, 1.0))
    return ERA5_COMP_GRID


def get_era5_monthly_grids(month_index: int):
    """
    250m Mevsimsel Ölçek İndirgeme (Delta / Oransal Downscaling):
    ERA5'in seçilen aydaki değerinin kendi yıllık ortalamasına oranını (mevsimsel çarpan)
    bilinear enterpolasyonla 560x920 (250m) matrise yayar ve Global Atlas (250m)
    topoğrafya/pürüzlülük haritasıyla çarpar. Böylece hem 250m gerçek tepe/vadi detayı
    hem de ERA5'in gerçek mevsimsel etkisi birlikte korunur.
    """
    if ERA5_DATA is None:
        return None, None
    if month_index in ERA5_MONTHLY_GRIDS:
        return ERA5_MONTHLY_GRIDS[month_index]

    lats = ERA5_DATA["lats"]
    lons = ERA5_DATA["lons"]
    n_lat, n_lon = len(lats), len(lons)

    sol_ratio_coarse = np.ones((n_lat, n_lon), dtype=np.float32)
    win_ratio_coarse = np.ones((n_lat, n_lon), dtype=np.float32)
    for i in range(n_lat):
        for j in range(n_lon):
            cell = ERA5_DATA["cells"][f"{i}_{j}"]
            ms = float(cell["monthly_solar"][month_index])
            mw = float(cell["monthly_wind"][month_index])
            ann_s = max(float(np.mean(cell["monthly_solar"])), 0.1)
            ann_w = max(float(np.mean(cell["monthly_wind"])), 0.1)
            sol_ratio_coarse[i, j] = ms / ann_s
            win_ratio_coarse[i, j] = mw / ann_w

    step_lat = abs(lats[1] - lats[0]) if n_lat > 1 else 0.25
    step_lon = abs(lons[1] - lons[0]) if n_lon > 1 else 0.25
    src_transform = transform_from_bounds(
        min(lons) - step_lon / 2.0,
        min(lats) - step_lat / 2.0,
        max(lons) + step_lon / 2.0,
        max(lats) + step_lat / 2.0,
        n_lon,
        n_lat,
    )

    h, w = DATA["shape"]
    dst_transform = DATA["transform"]
    sol_ratio_fine = np.ones((h, w), dtype=np.float32)
    win_ratio_fine = np.ones((h, w), dtype=np.float32)

    reproject(
        source=sol_ratio_coarse,
        destination=sol_ratio_fine,
        src_transform=src_transform,
        src_crs="EPSG:4326",
        dst_transform=dst_transform,
        dst_crs="EPSG:4326",
        resampling=Resampling.bilinear,
    )
    reproject(
        source=win_ratio_coarse,
        destination=win_ratio_fine,
        src_transform=src_transform,
        src_crs="EPSG:4326",
        dst_transform=dst_transform,
        dst_crs="EPSG:4326",
        resampling=Resampling.bilinear,
    )

    # 250m Downscaled Aylık Haritalar:
    # Güneş: Global Atlas PVOUT (kWh/kWp/yıl) -> günlük eşdeğer GHI (kWh/m²/gün) * mevsimsel oran
    # Rüzgar: Global Atlas 100m (m/s) * mevsimsel oran
    sol_fine = (DATA["solar"] / (365.0 * 0.78)) * sol_ratio_fine
    win_fine = DATA["wind"] * win_ratio_fine

    sea_mask = np.isnan(DATA["solar"]) | np.isnan(DATA["wind"])
    sol_fine[sea_mask] = np.nan
    win_fine[sea_mask] = np.nan

    ERA5_MONTHLY_GRIDS[month_index] = (sol_fine, win_fine)
    return sol_fine, win_fine


def min_max_normalize(arr: np.ndarray) -> np.ndarray:
    """Diziyi NaN değerlerini koruyarak [0, 1] aralığına Min-Max normalize eder."""
    valid = ~np.isnan(arr)
    if not np.any(valid):
        return np.full_like(arr, np.nan, dtype=np.float32)
    vmin = np.nanmin(arr)
    vmax = np.nanmax(arr)
    if np.isclose(vmax, vmin):
        out = np.full_like(arr, np.nan, dtype=np.float32)
        out[valid] = 0.5
        return out
    return (arr - vmin) / (vmax - vmin)


def parse_solar_weight(raw_val) -> float:
    """Kullanıcıdan gelen güneş ağırlığını [0.0, 1.0] aralığında güvenli float'a çevirir."""
    try:
        w = float(raw_val)
    except (TypeError, ValueError):
        w = 0.5
    return float(np.clip(w, 0.0, 1.0))


def parse_slope_weight(raw_val) -> float:
    """Eğim ağırlığını [0.0, 0.5] aralığında güvenli float'a çevirir (varsayılan 0.15 = %15)."""
    try:
        w = float(raw_val)
    except (TypeError, ValueError):
        w = 0.15
    return float(np.clip(w, 0.0, 0.50))


def parse_comp_weight(raw_val) -> float:
    """Tamamlayıcılık ağırlığını [0.0, 0.4] aralığında güvenli float'a çevirir (varsayılan 0.15 = %15)."""
    try:
        w = float(raw_val)
    except (TypeError, ValueError):
        w = 0.15
    return float(np.clip(w, 0.0, 0.40))


def parse_max_slope(raw_val):
    """Maksimum izin verilen eğim açısını (derece) çözer; <=0 veya None ise limit kapalıdır."""
    if raw_val is None or raw_val == "" or str(raw_val).lower() in ("none", "off", "0"):
        return None
    try:
        v = float(raw_val)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return 15.0


def compute_slope_norm(slope_arr, max_slope_deg):
    """Eğim uygunluk skoru [0, 1]: 0° düz arazi = 1.0 (en iyi), eğim arttıkça 0'a iner."""
    ref_max = float(max_slope_deg) if (max_slope_deg is not None and max_slope_deg > 0) else 35.0
    return np.clip(1.0 - (slope_arr / max(ref_max, 1e-6)), 0.0, 1.0)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/metadata", methods=["GET"])
def metadata():
    b = DATA["bounds"]
    return jsonify(
        {
            "bounds": {
                "min_lon": b.left,
                "min_lat": b.bottom,
                "max_lon": b.right,
                "max_lat": b.top,
            },
            "shape": DATA["shape"],
            "crs": DATA["crs"],
            "global_stats": DATA["global_stats"],
            "era5_available": ERA5_DATA is not None,
            "era5_metadata": ERA5_DATA["metadata"] if ERA5_DATA else None,
            "era5_months": ERA5_DATA["month_labels"] if ERA5_DATA else [],
        }
    )


@app.route("/api/era5_timeseries", methods=["GET"])
def era5_timeseries():
    """Verilen (lat, lon) koordinatına en yakın 0.25° ERA5 hücresinin günlük/aylık zaman serisini döndürür."""
    if ERA5_DATA is None:
        return jsonify({"available": False, "error": "ERA5 zaman serisi verisi henüz üretilmemiş."}), 404

    lat = request.args.get("lat", type=float)
    lon = request.args.get("lon", type=float)
    if lat is None or lon is None:
        return jsonify({"error": "lat ve lon parametreleri gereklidir."}), 400

    lats = np.array(ERA5_DATA["lats"], dtype=float)
    lons = np.array(ERA5_DATA["lons"], dtype=float)
    i = int(np.argmin(np.abs(lats - lat)))
    j = int(np.argmin(np.abs(lons - lon)))
    cell = ERA5_DATA["cells"][f"{i}_{j}"]

    return jsonify(
        {
            "available": True,
            "metadata": ERA5_DATA["metadata"],
            "daily_dates": ERA5_DATA["daily_dates"],
            "month_labels": ERA5_DATA["month_labels"],
            "cell": cell,
        }
    )


@app.route("/api/query_point", methods=["GET", "POST"])
def query_point():
    """
    Haritada tıklanan koordinattaki (lat, lon) Güneş (PVOUT - kWh/kWp),
    Rüzgar (m/s) ve ağırlıklı Hibrit Potansiyel Skorunu (0-100 arası) döndürür.
    """
    if request.method == "POST":
        payload = request.get_json(silent=True) or {}
        lat = payload.get("lat")
        lon = payload.get("lon")
        p_solar = parse_solar_weight(payload.get("solar_weight", 0.5))
        w_slope = parse_slope_weight(payload.get("slope_weight", 0.15))
        w_comp = parse_comp_weight(payload.get("comp_weight", 0.15))
        max_slope_deg = parse_max_slope(payload.get("max_slope_deg", 15.0))
        month_index = payload.get("month_index", None)
    else:
        lat = request.args.get("lat", type=float)
        lon = request.args.get("lon", type=float)
        p_solar = parse_solar_weight(request.args.get("solar_weight", 0.5))
        w_slope = parse_slope_weight(request.args.get("slope_weight", 0.15))
        w_comp = parse_comp_weight(request.args.get("comp_weight", 0.15))
        max_slope_deg = parse_max_slope(request.args.get("max_slope_deg", 15.0))
        month_index = request.args.get("month_index", default=None, type=int)

    if DATA["slope"] is None:
        w_slope = 0.0
    comp_grid = get_era5_comp_grid()
    if comp_grid is None:
        w_comp = 0.0
    rem = max(0.0, 1.0 - w_slope - w_comp)
    w_solar = rem * p_solar
    w_wind = rem * (1.0 - p_solar)

    if lat is None or lon is None:
        return jsonify({"error": "Geçersiz koordinat (lat, lon gerekli)."}), 400

    lat = float(lat)
    lon = float(lon)
    b = DATA["bounds"]

    if not (b.left <= lon <= b.right and b.bottom <= lat <= b.top):
        return jsonify(
            {
                "valid": False,
                "reason": "out_of_bounds",
                "message": "Seçilen nokta Muğla pilot bölgesi sınırları dışındadır.",
                "lat": lat,
                "lon": lon,
            }
        )

    transform = DATA["transform"]
    col, row = ~transform * (lon, lat)
    row_idx, col_idx = int(np.floor(row)), int(np.floor(col))
    height, width = DATA["shape"]

    if not (0 <= row_idx < height and 0 <= col_idx < width):
        return jsonify(
            {
                "valid": False,
                "reason": "out_of_bounds",
                "message": "Seçilen nokta veri matrisi sınırları dışındadır.",
                "lat": lat,
                "lon": lon,
            }
        )

    is_monthly = False
    period_label = "Yıllık (Global Atlas 250m)"
    solar_unit = "kWh/kWp/yıl"

    if month_index is not None and ERA5_DATA is not None and 0 <= int(month_index) < len(ERA5_DATA["month_labels"]):
        m_idx = int(month_index)
        full_solar, full_wind = get_era5_monthly_grids(m_idx)
        solar_val = float(full_solar[row_idx, col_idx])
        wind_val = float(full_wind[row_idx, col_idx])
        s_min, s_max = float(np.nanmin(full_solar)), float(np.nanmax(full_solar))
        w_min, w_max = float(np.nanmin(full_wind)), float(np.nanmax(full_wind))
        is_monthly = True
        period_label = f"{ERA5_DATA['month_labels'][m_idx]} (ERA5)"
        solar_unit = "kWh/m²/gün"
    else:
        solar_val = float(DATA["solar"][row_idx, col_idx])
        wind_val = float(DATA["wind"][row_idx, col_idx])
        stats = DATA["global_stats"]
        s_min, s_max = stats["solar_min"], stats["solar_max"]
        w_min, w_max = stats["wind_min"], stats["wind_max"]

    if np.isnan(solar_val) or np.isnan(wind_val):
        return jsonify(
            {
                "valid": False,
                "reason": "nodata",
                "message": "Deniz / Su yüzeyi veya veri olmayan alan (NoData).",
                "lat": lat,
                "lon": lon,
            }
        )

    norm_solar = (solar_val - s_min) / max(s_max - s_min, 1e-6)
    norm_wind = (wind_val - w_min) / max(w_max - w_min, 1e-6)
    norm_solar = float(np.clip(norm_solar, 0.0, 1.0))
    norm_wind = float(np.clip(norm_wind, 0.0, 1.0))

    elev_val = None
    slope_deg_val = None
    slope_pct_val = None
    norm_slope = 1.0
    slope_excluded = False

    if DATA["dem"] is not None and DATA["slope"] is not None:
        raw_elev = float(DATA["dem"][row_idx, col_idx])
        raw_slp = float(DATA["slope"][row_idx, col_idx])
        if not np.isnan(raw_elev):
            elev_val = round(raw_elev, 1)
        if not np.isnan(raw_slp):
            slope_deg_val = round(raw_slp, 2)
            slope_pct_val = round(float(np.tan(np.deg2rad(raw_slp)) * 100.0), 1)
            norm_slope = float(compute_slope_norm(raw_slp, max_slope_deg))
            if max_slope_deg is not None and raw_slp > max_slope_deg:
                slope_excluded = True

    norm_comp = 0.5
    if comp_grid is not None:
        raw_c = float(comp_grid[row_idx, col_idx])
        if not np.isnan(raw_c):
            norm_comp = float(np.clip(raw_c, 0.0, 1.0))

    hybrid_score_0_100 = (
        w_solar * norm_solar
        + w_wind * norm_wind
        + w_slope * norm_slope
        + w_comp * norm_comp
    ) * 100.0

    return jsonify(
        {
            "valid": True,
            "is_monthly": is_monthly,
            "period_label": period_label,
            "solar_unit": solar_unit,
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "solar_kwh_kwp": round(solar_val, 2),
            "wind_ms": round(wind_val, 2),
            "elevation_m": elev_val,
            "slope_deg": slope_deg_val,
            "slope_pct": slope_pct_val,
            "norm_solar_pct": round(norm_solar * 100.0, 1),
            "norm_wind_pct": round(norm_wind * 100.0, 1),
            "norm_slope_pct": round(norm_slope * 100.0, 1),
            "norm_comp_pct": round(norm_comp * 100.0, 1),
            "slope_excluded": slope_excluded,
            "max_slope_deg": max_slope_deg,
            "solar_weight": round(w_solar, 3),
            "wind_weight": round(w_wind, 3),
            "slope_weight": round(w_slope, 3),
            "comp_weight": round(w_comp, 3),
            "hybrid_score": round(hybrid_score_0_100, 1),
        }
    )


@app.route("/api/suitability", methods=["POST"])
def suitability():
    """
    Seçilen Bounding Box, mod ('solar', 'wind', 'hybrid') ve ağırlıklara göre:
    1. Bölgedeki verileri Min-Max normalizasyonu ile [0, 1] aralığına çeker.
    2. Hibrit Skor = w_solar * Norm_Solar + (1 - w_solar) * Norm_Wind hesaplar.
    3. Deniz/su yüzeylerindeki NoData/NaN pikselleri şeffaf yaparak RGBA ısı haritası üretir.
    4. Seçilen alandaki En Uygun Kurulum Noktasını (Best Optimal Location) bulur.
    """
    payload = request.get_json(silent=True) or {}
    mode = payload.get("mode", "hybrid").lower()
    if mode not in ("solar", "wind", "hybrid"):
        mode = "hybrid"

    p_solar = parse_solar_weight(payload.get("solar_weight", 0.5))
    w_slope = parse_slope_weight(payload.get("slope_weight", 0.15))
    w_comp = parse_comp_weight(payload.get("comp_weight", 0.15))
    max_slope_deg = parse_max_slope(payload.get("max_slope_deg", 15.0))
    if DATA["slope"] is None:
        w_slope = 0.0
    comp_grid = get_era5_comp_grid()
    if comp_grid is None:
        w_comp = 0.0
    rem = max(0.0, 1.0 - w_slope - w_comp)
    w_solar = rem * p_solar
    w_wind = rem * (1.0 - p_solar)
    month_index = payload.get("month_index", None)

    is_monthly = False
    period_label = "Yıllık (Global Atlas 250m)"
    solar_unit = "kWh/kWp/yıl"

    if month_index is not None and ERA5_DATA is not None:
        try:
            m_idx = int(month_index)
            if 0 <= m_idx < len(ERA5_DATA["month_labels"]):
                full_solar, full_wind = get_era5_monthly_grids(m_idx)
                is_monthly = True
                period_label = f"{ERA5_DATA['month_labels'][m_idx]} (ERA5)"
                solar_unit = "kWh/m²/gün"
            else:
                full_solar, full_wind = DATA["solar"], DATA["wind"]
        except (TypeError, ValueError):
            full_solar, full_wind = DATA["solar"], DATA["wind"]
    else:
        full_solar, full_wind = DATA["solar"], DATA["wind"]

    b = DATA["bounds"]
    bbox = payload.get("bbox") or {}
    min_lon = float(bbox.get("min_lon", b.left))
    min_lat = float(bbox.get("min_lat", b.bottom))
    max_lon = float(bbox.get("max_lon", b.right))
    max_lat = float(bbox.get("max_lat", b.top))

    clipped_min_lon = max(b.left, min(min_lon, max_lon))
    clipped_max_lon = min(b.right, max(min_lon, max_lon))
    clipped_min_lat = max(b.bottom, min(min_lat, max_lat))
    clipped_max_lat = min(b.top, max(min_lat, max_lat))

    if clipped_max_lon <= clipped_min_lon or clipped_max_lat <= clipped_min_lat:
        return (
            jsonify(
                {
                    "error": "Seçilen alan Muğla pilot bölgesi sınırları dışında kaldı. Lütfen Muğla sınırları içinde bir alan seçin."
                }
            ),
            400,
        )

    transform = DATA["transform"]
    height, width = DATA["shape"]

    win = window_from_bounds(
        clipped_min_lon,
        clipped_min_lat,
        clipped_max_lon,
        clipped_max_lat,
        transform=transform,
    )

    row_start = max(0, int(np.floor(win.row_off)))
    row_stop = min(height, int(np.ceil(win.row_off + win.height)))
    col_start = max(0, int(np.floor(win.col_off)))
    col_stop = min(width, int(np.ceil(win.col_off + win.width)))

    if row_stop <= row_start or col_stop <= col_start:
        return jsonify({"error": "Seçilen alan çok küçük veya geçersiz."}), 400

    sub_solar = full_solar[row_start:row_stop, col_start:col_stop].copy()
    sub_wind = full_wind[row_start:row_stop, col_start:col_stop].copy()
    sub_dem = DATA["dem"][row_start:row_stop, col_start:col_stop].copy() if DATA["dem"] is not None else None
    sub_slope = DATA["slope"][row_start:row_stop, col_start:col_stop].copy() if DATA["slope"] is not None else None

    land_mask = (~np.isnan(sub_solar)) & (~np.isnan(sub_wind))
    if not np.any(land_mask):
        return (
            jsonify(
                {
                    "error": "Seçilen alanda geçerli kara verisi bulunmuyor (tamamı deniz/su yüzeyi)."
                }
            ),
            400,
        )

    # Eğim kısıtı (Hard Exclusion): max_slope_deg üzerindeki dik yamaçları ele
    steep_mask = np.zeros_like(land_mask, dtype=bool)
    if sub_slope is not None and max_slope_deg is not None:
        steep_mask = land_mask & (~np.isnan(sub_slope)) & (sub_slope > max_slope_deg)

    valid_mask = land_mask & (~steep_mask)
    if not np.any(valid_mask):
        return (
            jsonify(
                {
                    "error": f"Seçilen alandaki tüm araziler maksimum eğim sınırının ({max_slope_deg}°) üzerinde! Eğim limitini yükseltin."
                }
            ),
            400,
        )

    # Sadece uygun (dik olmayan) kara pikselleri üzerinde normalize et
    sub_solar_ok = np.where(valid_mask, sub_solar, np.nan)
    sub_wind_ok = np.where(valid_mask, sub_wind, np.nan)

    norm_solar = min_max_normalize(sub_solar_ok)
    norm_wind = min_max_normalize(sub_wind_ok)

    if sub_slope is not None:
        norm_slope = np.where(valid_mask, compute_slope_norm(np.nan_to_num(sub_slope, nan=0.0), max_slope_deg), np.nan)
    else:
        norm_slope = np.where(valid_mask, 1.0, np.nan)

    if comp_grid is not None:
        sub_comp = comp_grid[row_start:row_stop, col_start:col_stop]
        norm_comp = np.where(valid_mask, np.nan_to_num(sub_comp, nan=0.5), np.nan)
    else:
        norm_comp = np.where(valid_mask, 0.5, np.nan)

    hybrid_norm = (
        w_solar * norm_solar
        + w_wind * norm_wind
        + w_slope * norm_slope
        + w_comp * norm_comp
    )

    if mode == "solar":
        active_grid = (1.0 - w_slope) * norm_solar + w_slope * norm_slope
        mode_label = f"Solar + Eğim ({1.0 - w_slope:.2f}×Güneş + {w_slope:.2f}×Eğim)"
    elif mode == "wind":
        active_grid = (1.0 - w_slope) * norm_wind + w_slope * norm_slope
        mode_label = f"Wind + Eğim ({1.0 - w_slope:.2f}×Rüzgar + {w_slope:.2f}×Eğim)"
    else:
        active_grid = hybrid_norm
        mode_label = f"Hybrid MCDA ({w_solar:.2f}×G + {w_wind:.2f}×R + {w_slope:.2f}×E + {w_comp:.2f}×T)"

    flat_idx = int(np.nanargmax(active_grid))
    best_r_local, best_c_local = np.unravel_index(flat_idx, active_grid.shape)
    best_r_global = row_start + int(best_r_local)
    best_c_global = col_start + int(best_c_local)

    best_lon, best_lat = transform_xy(
        transform, best_r_global, best_c_global, offset="center"
    )

    best_solar_val = float(sub_solar[best_r_local, best_c_local])
    best_wind_val = float(sub_wind[best_r_local, best_c_local])
    best_norm_solar = float(norm_solar[best_r_local, best_c_local])
    best_norm_wind = float(norm_wind[best_r_local, best_c_local])
    best_norm_slope = float(norm_slope[best_r_local, best_c_local])
    best_norm_comp = float(norm_comp[best_r_local, best_c_local])
    best_hybrid_val = float(hybrid_norm[best_r_local, best_c_local])
    best_mode_score = float(active_grid[best_r_local, best_c_local])

    best_elev = round(float(sub_dem[best_r_local, best_c_local]), 1) if sub_dem is not None and not np.isnan(sub_dem[best_r_local, best_c_local]) else None
    best_slope_deg = round(float(sub_slope[best_r_local, best_c_local]), 2) if sub_slope is not None and not np.isnan(sub_slope[best_r_local, best_c_local]) else None
    best_slope_pct = round(float(np.tan(np.deg2rad(best_slope_deg)) * 100.0), 1) if best_slope_deg is not None else None

    west, north = transform * (col_start, row_start)
    east, south = transform * (col_stop, row_stop)

    safe_grid = np.nan_to_num(active_grid, nan=0.0)
    rgba = (SUITABILITY_CMAP(np.clip(safe_grid, 0.0, 1.0)) * 255).astype(np.uint8)
    rgba[~land_mask, 3] = 0                    # Deniz tamamen şeffaf
    rgba[valid_mask, 3] = 210                  # Uygun kara yarı saydam renkli
    # Elenen dik yamaçları koyu kurşun gri olarak görsel maskele
    rgba[steep_mask, 0] = 30
    rgba[steep_mask, 1] = 41
    rgba[steep_mask, 2] = 59
    rgba[steep_mask, 3] = 145

    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

    total_land_px = int(np.sum(land_mask))
    excluded_px = int(np.sum(steep_mask))
    excluded_pct = round((excluded_px / max(total_land_px, 1)) * 100.0, 1)
    slope_mean_val = round(float(np.nanmean(sub_slope[land_mask])), 2) if sub_slope is not None else None

    return jsonify(
        {
            "mode": mode,
            "mode_label": mode_label,
            "is_monthly": is_monthly,
            "period_label": period_label,
            "solar_unit": solar_unit,
            "solar_weight": round(w_solar, 3),
            "wind_weight": round(w_wind, 3),
            "slope_weight": round(w_slope, 3),
            "comp_weight": round(w_comp, 3),
            "max_slope_deg": max_slope_deg,
            "image_data_url": f"data:image/png;base64,{b64_png}",
            "overlay_bounds": [[float(south), float(west)], [float(north), float(east)]],
            "best_location": {
                "lat": round(float(best_lat), 5),
                "lon": round(float(best_lon), 5),
                "solar_kwh_kwp": round(best_solar_val, 2),
                "wind_ms": round(best_wind_val, 2),
                "elevation_m": best_elev,
                "slope_deg": best_slope_deg,
                "slope_pct": best_slope_pct,
                "norm_solar": round(best_norm_solar, 3),
                "norm_wind": round(best_norm_wind, 3),
                "norm_slope": round(best_norm_slope, 3),
                "norm_comp": round(best_norm_comp, 3),
                "hybrid_score_0_1": round(best_hybrid_val, 3),
                "hybrid_score_0_100": round(best_hybrid_val * 100.0, 1),
                "active_mode_score_0_100": round(best_mode_score * 100.0, 1),
            },
            "region_stats": {
                "valid_pixels": int(np.sum(valid_mask)),
                "total_land_pixels": total_land_px,
                "excluded_steep_pixels": excluded_px,
                "excluded_steep_pct": excluded_pct,
                "slope_mean_deg": slope_mean_val,
                "solar_min": round(float(np.nanmin(sub_solar_ok)), 2),
                "solar_max": round(float(np.nanmax(sub_solar_ok)), 2),
                "solar_mean": round(float(np.nanmean(sub_solar_ok)), 2),
                "wind_min": round(float(np.nanmin(sub_wind_ok)), 2),
                "wind_max": round(float(np.nanmax(sub_wind_ok)), 2),
                "wind_mean": round(float(np.nanmean(sub_wind_ok)), 2),
            },
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
