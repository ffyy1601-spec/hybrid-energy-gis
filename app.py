import base64
import io
import os
import numpy as np
import rasterio
from rasterio.windows import from_bounds as window_from_bounds
from rasterio.transform import xy as transform_xy
from flask import Flask, jsonify, render_template, request
import matplotlib
import matplotlib.cm as cm
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

# GUI olmayan arka plan kullanımı için Agg backend
matplotlib.use("Agg")

app = Flask(__name__, template_folder=".")

SOLAR_TIF = "mugla_solar.tif"
WIND_TIF = "mugla_wind.tif"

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

    # Tüm Muğla için global min-max değerleri (nokta sorgulamada 0-100 skoru için)
    s_min, s_max = float(np.nanmin(solar_data)), float(np.nanmax(solar_data))
    w_min, w_max = float(np.nanmin(wind_data)), float(np.nanmax(wind_data))

    return {
        "solar": solar_data,
        "wind": wind_data,
        "transform": transform,
        "bounds": bounds,
        "crs": crs,
        "shape": solar_data.shape,
        "global_stats": {
            "solar_min": s_min,
            "solar_max": s_max,
            "wind_min": w_min,
            "wind_max": w_max,
        },
    }


DATA = load_datasets()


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
        }
    )


@app.route("/api/query_point", methods=["GET", "POST"])
def query_point():
    """
    Haritada tıklanan koordinattaki (lat, lon) Güneş (PVOUT - kWh/kWp),
    Rüzgar (m/s) ve Hibrit Potansiyel Skorunu (0-100 arası) döndürür.
    """
    if request.method == "POST":
        payload = request.get_json(silent=True) or {}
        lat = payload.get("lat")
        lon = payload.get("lon")
    else:
        lat = request.args.get("lat", type=float)
        lon = request.args.get("lon", type=float)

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

    solar_val = float(DATA["solar"][row_idx, col_idx])
    wind_val = float(DATA["wind"][row_idx, col_idx])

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

    stats = DATA["global_stats"]
    norm_solar = (solar_val - stats["solar_min"]) / max(
        stats["solar_max"] - stats["solar_min"], 1e-6
    )
    norm_wind = (wind_val - stats["wind_min"]) / max(
        stats["wind_max"] - stats["wind_min"], 1e-6
    )
    norm_solar = float(np.clip(norm_solar, 0.0, 1.0))
    norm_wind = float(np.clip(norm_wind, 0.0, 1.0))
    hybrid_score_0_100 = (0.5 * norm_solar + 0.5 * norm_wind) * 100.0

    return jsonify(
        {
            "valid": True,
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "solar_kwh_kwp": round(solar_val, 2),
            "wind_ms": round(wind_val, 2),
            "norm_solar_pct": round(norm_solar * 100.0, 1),
            "norm_wind_pct": round(norm_wind * 100.0, 1),
            "hybrid_score": round(hybrid_score_0_100, 1),
        }
    )


@app.route("/api/suitability", methods=["POST"])
def suitability():
    """
    Seçilen Bounding Box ve moda ('solar', 'wind', 'hybrid') göre:
    1. Bölgedeki verileri Min-Max normalizasyonu ile [0, 1] aralığına çeker.
    2. Hibrit Skor = 0.5 * Norm_Solar + 0.5 * Norm_Wind hesaplar.
    3. Deniz/su yüzeylerindeki NoData/NaN pikselleri şeffaf yaparak RGBA ısı haritası üretir.
    4. Seçilen alandaki En Uygun Kurulum Noktasını (Best Optimal Location) bulur.
    """
    payload = request.get_json(silent=True) or {}
    mode = payload.get("mode", "hybrid").lower()
    if mode not in ("solar", "wind", "hybrid"):
        mode = "hybrid"

    b = DATA["bounds"]
    bbox = payload.get("bbox") or {}
    min_lon = float(bbox.get("min_lon", b.left))
    min_lat = float(bbox.get("min_lat", b.bottom))
    max_lon = float(bbox.get("max_lon", b.right))
    max_lat = float(bbox.get("max_lat", b.top))

    # Muğla sınırları ile kesişimini al (clipping)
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

    sub_solar = DATA["solar"][row_start:row_stop, col_start:col_stop].copy()
    sub_wind = DATA["wind"][row_start:row_stop, col_start:col_stop].copy()

    valid_mask = (~np.isnan(sub_solar)) & (~np.isnan(sub_wind))
    if not np.any(valid_mask):
        return (
            jsonify(
                {
                    "error": "Seçilen alanda geçerli kara verisi bulunmuyor (tamamı deniz/su yüzeyi)."
                }
            ),
            400,
        )

    # Min-Max Normalizasyonu [0, 1]
    norm_solar = min_max_normalize(sub_solar)
    norm_wind = min_max_normalize(sub_wind)
    hybrid_norm = 0.5 * norm_solar + 0.5 * norm_wind

    if mode == "solar":
        active_grid = norm_solar
        mode_label = "Solar Mode (Güneş Potansiyeli)"
    elif mode == "wind":
        active_grid = norm_wind
        mode_label = "Wind Mode (Rüzgar Potansiyeli)"
    else:
        active_grid = hybrid_norm
        mode_label = "Hybrid Mode (0.5 × Güneş + 0.5 × Rüzgar)"

    # En Uygun Kurulum Noktası (Best Optimal Location) tespiti
    flat_idx = int(np.nanargmax(active_grid))
    best_r_local, best_c_local = np.unravel_index(flat_idx, active_grid.shape)
    best_r_global = row_start + int(best_r_local)
    best_c_global = col_start + int(best_c_local)

    best_lon, best_lat = transform_xy(
        transform, best_r_global, best_c_global, offset="center"
    )

    best_solar_val = float( sub_solar[best_r_local, best_c_local] )
    best_wind_val = float( sub_wind[best_r_local, best_c_local] )
    best_norm_solar = float( norm_solar[best_r_local, best_c_local] )
    best_norm_wind = float( norm_wind[best_r_local, best_c_local] )
    best_hybrid_val = float( hybrid_norm[best_r_local, best_c_local] )
    best_mode_score = float( active_grid[best_r_local, best_c_local] )

    # Seçilen pencerenin tam coğrafi sınırlarını hesapla (Leaflet imageOverlay için)
    west, north = transform * (col_start, row_start)
    east, south = transform * (col_stop, row_stop)

    # Colormap uygula (Mavi -> Yeşil -> Sarı -> Kırmızı) ve Deniz/NoData alanları şeffaf yap
    safe_grid = np.nan_to_num(active_grid, nan=0.0)
    rgba = (SUITABILITY_CMAP(np.clip(safe_grid, 0.0, 1.0)) * 255).astype(np.uint8)
    rgba[~valid_mask, 3] = 0      # Deniz ve NoData pikselleri tamamen şeffaf
    rgba[valid_mask, 3] = 210     # Geçerli kara pikselleri yarı saydam

    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

    return jsonify(
        {
            "mode": mode,
            "mode_label": mode_label,
            "image_data_url": f"data:image/png;base64,{b64_png}",
            "overlay_bounds": [[float(south), float(west)], [float(north), float(east)]],
            "best_location": {
                "lat": round(float(best_lat), 5),
                "lon": round(float(best_lon), 5),
                "solar_kwh_kwp": round(best_solar_val, 2),
                "wind_ms": round(best_wind_val, 2),
                "norm_solar": round(best_norm_solar, 3),
                "norm_wind": round(best_norm_wind, 3),
                "hybrid_score_0_1": round(best_hybrid_val, 3),
                "hybrid_score_0_100": round(best_hybrid_val * 100.0, 1),
                "active_mode_score_0_100": round(best_mode_score * 100.0, 1),
            },
            "region_stats": {
                "valid_pixels": int(np.sum(valid_mask)),
                "solar_min": round(float(np.nanmin(sub_solar)), 2),
                "solar_max": round(float(np.nanmax(sub_solar)), 2),
                "solar_mean": round(float(np.nanmean(sub_solar)), 2),
                "wind_min": round(float(np.nanmin(sub_wind)), 2),
                "wind_max": round(float(np.nanmax(sub_wind)), 2),
                "wind_mean": round(float(np.nanmean(sub_wind)), 2),
            },
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
