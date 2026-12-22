import os
import urllib.request
import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling

RAW_DIR = "dem_raw"
os.makedirs(RAW_DIR, exist_ok=True)

REF_SOLAR_TIF = "mugla_solar.tif"
REF_WIND_TIF = "mugla_wind.tif"
OUT_DEM_TIF = "mugla_dem.tif"
OUT_SLOPE_TIF = "mugla_slope.tif"

# Muğla Bounding Box [27.1..29.4, 36.2..37.6] kapsayan 6 adet 1°x1° ESA Copernicus DEM GLO-90 karesi
TILES = [
    (36, 27), (36, 28), (36, 29),
    (37, 27), (37, 28), (37, 29),
]


def download_tile(lat: int, lon: int) -> str:
    name = f"Copernicus_DSM_COG_30_N{lat:02d}_00_E{lon:03d}_00_DEM"
    local_path = os.path.join(RAW_DIR, f"{name}.tif")
    if os.path.exists(local_path) and os.path.getsize(local_path) > 10000:
        print(f"  [MEVCUT] {name}.tif")
        return local_path

    url = f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif"
    print(f"  [İNDİRİLİYOR] {name}.tif ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mugla-Hybrid-GIS/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(local_path, "wb") as out:
        out.write(resp.read())
    return local_path


def compute_slope_degrees(dem: np.ndarray, transform) -> np.ndarray:
    """
    90 m doğal çözünürlükte coğrafi (EPSG:4326) DEM matrisinden gerçek metre
    mesafeleri (dx = dlon * 111320 * cos(lat), dy = dlat * 111320) kullanarak
    arazi eğimini derece (°) cinsinden hesaplar.
    """
    nrows, ncols = dem.shape
    res_lon = abs(transform.a)
    res_lat = abs(transform.e)

    # Her satırın enlemi
    rows = np.arange(nrows, dtype=np.float64)
    lats_deg = transform.f + (rows + 0.5) * transform.e
    lats_rad = np.deg2rad(lats_deg)

    dy_m = res_lat * 111320.0
    dx_m = (res_lon * 111320.0 * np.cos(lats_rad))[:, None]  # (nrows, 1)

    dz_dy, dz_dx = np.gradient(dem.astype(np.float64))
    dz_dy = dz_dy / dy_m
    dz_dx = dz_dx / dx_m

    slope_rad = np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))
    slope_deg = np.rad2deg(slope_rad).astype(np.float32)
    return np.clip(slope_deg, 0.0, 90.0)


def main():
    if not os.path.exists(REF_SOLAR_TIF) or not os.path.exists(REF_WIND_TIF):
        raise FileNotFoundError("Önce preprocess_mugla.py çalıştırılmalıdır (mugla_solar.tif bulunamadı).")

    print("1/4 ESA Copernicus DEM GLO-90 (90m) uydu kareleri indiriliyor...")
    tile_paths = []
    for lat, lon in TILES:
        try:
            tile_paths.append(download_tile(lat, lon))
        except Exception as e:
            print(f"  [UYARI] N{lat} E{lon} indirilemedi (tamamı deniz olabilir): {e}")

    print("2/4 DEM kareleri birleştiriliyor ve 90m doğal çözünürlükte eğim (°) hesaplanıyor...")
    srcs = [rasterio.open(p) for p in tile_paths]
    mosaic, mosaic_transform = merge(srcs)
    src_crs = srcs[0].crs
    for s in srcs:
        s.close()

    dem_90m = mosaic[0].astype(np.float32)
    dem_90m = np.nan_to_num(dem_90m, nan=0.0)
    slope_90m = compute_slope_degrees(dem_90m, mosaic_transform)

    print("3/4 Muğla 560x920 (250m) ortak ızgarasına hizalanıyor ve kara maskesi uygulanıyor...")
    with rasterio.open(REF_SOLAR_TIF) as ref_s, rasterio.open(REF_WIND_TIF) as ref_w:
        ref_solar = ref_s.read(1).astype(np.float32)
        ref_wind = ref_w.read(1).astype(np.float32)
        dst_transform = ref_s.transform
        dst_crs = ref_s.crs
        dst_h, dst_w = ref_s.height, ref_s.width

    sea_mask = np.isnan(ref_solar) | np.isnan(ref_wind) | (ref_solar <= 0) | (ref_wind <= 0)

    dst_dem = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
    dst_slope = np.full((dst_h, dst_w), np.nan, dtype=np.float32)

    reproject(
        source=dem_90m,
        destination=dst_dem,
        src_transform=mosaic_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=Resampling.bilinear,
    )
    reproject(
        source=slope_90m,
        destination=dst_slope,
        src_transform=mosaic_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=Resampling.bilinear,
    )

    dst_dem[sea_mask] = np.nan
    dst_slope[sea_mask] = np.nan
    dst_slope = np.where(np.isnan(dst_slope), np.nan, np.clip(dst_slope, 0.0, 90.0))

    # Sıkıştırmasız Float32 GeoTIFF (hem Flask rasterio hem GitHub Pages GeoTIFF.js uyumlu)
    profile = {
        "driver": "GTiff",
        "height": dst_h,
        "width": dst_w,
        "count": 1,
        "dtype": "float32",
        "crs": dst_crs,
        "transform": dst_transform,
        "nodata": np.nan,
    }

    print("4/4 mugla_dem.tif ve mugla_slope.tif kaydediliyor...")
    with rasterio.open(OUT_DEM_TIF, "w", **profile) as dst:
        dst.write(dst_dem, 1)
    with rasterio.open(OUT_SLOPE_TIF, "w", **profile) as dst:
        dst.write(dst_slope, 1)

    valid_slope = dst_slope[~np.isnan(dst_slope)]
    pct_over_15 = float(np.mean(valid_slope > 15.0) * 100.0)
    pct_over_20 = float(np.mean(valid_slope > 20.0) * 100.0)

    print("\n--- Muğla DEM & Eğim Ön İşleme Tamamlandı ---")
    print(f"{OUT_DEM_TIF}   -> Boyut: {dst_dem.shape}, Rakım: {np.nanmin(dst_dem):.1f} m – {np.nanmax(dst_dem):.1f} m (Ort: {np.nanmean(dst_dem):.1f} m)")
    print(f"{OUT_SLOPE_TIF} -> Boyut: {dst_slope.shape}, Eğim: {np.nanmin(dst_slope):.2f}° – {np.nanmax(dst_slope):.2f}° (Ort: {np.nanmean(dst_slope):.2f}°)")
    print(f"Eğimi > 15° olan dik arazi oranı: %{pct_over_15:.1f} | > 20° olan: %{pct_over_20:.1f}")


if __name__ == "__main__":
    main()
