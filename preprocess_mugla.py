import os
import shutil
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling

# Muğla Pilot Bölgesi Sınırları (Bounding Box)
MIN_LON = 27.1
MIN_LAT = 36.2
MAX_LON = 29.4
MAX_LAT = 37.6

TARGET_CRS = "EPSG:4326"
# 0.0025 derece (~250m) çözünürlük ile birebir aynı matris boyutu:
# Genişlik: (29.4 - 27.1) / 0.0025 = 920 piksel
# Yükseklik: (37.6 - 36.2) / 0.0025 = 560 piksel
TARGET_WIDTH = int(round((MAX_LON - MIN_LON) / 0.0025))
TARGET_HEIGHT = int(round((MAX_LAT - MIN_LAT) / 0.0025))

SOLAR_INPUT = "turkey_solar.tif"
WIND_INPUT = "turkey_wind.tif"
WIND_ALT_INPUT = "TUR_wind-speed_100m.tif"

SOLAR_OUTPUT = "mugla_solar.tif"
WIND_OUTPUT = "mugla_wind.tif"


def resolve_wind_input() -> str:
    """turkey_wind.tif yoksa TUR_wind-speed_100m.tif dosyasını turkey_wind.tif olarak kopyalar ve kullanır."""
    if os.path.exists(WIND_INPUT):
        return WIND_INPUT
    if os.path.exists(WIND_ALT_INPUT):
        print(f"[BİLGİ] '{WIND_INPUT}' bulunamadı, '{WIND_ALT_INPUT}' -> '{WIND_INPUT}' olarak kopyalanıyor...")
        shutil.copyfile(WIND_ALT_INPUT, WIND_INPUT)
        return WIND_INPUT
    raise FileNotFoundError(f"Rüzgar verisi bulunamadı: '{WIND_INPUT}' veya '{WIND_ALT_INPUT}'")


def clip_and_reproject(input_path: str, target_transform, target_width: int, target_height: int) -> np.ndarray:
    """
    Verilen GeoTIFF dosyasını hedef CRS (EPSG:4326), hedef Bounding Box transformu
    ve hedef piksel matris boyutuna (target_height, target_width) göre keser ve yeniden örnekler.
    """
    with rasterio.open(input_path) as src:
        src_data = src.read(1).astype(np.float32)
        src_nodata = src.nodata

        # Deniz/su yüzeylerindeki NoData, NaN veya geçersiz (<= 0) değerleri NaN yap
        if src_nodata is not None and not np.isnan(src_nodata):
            src_data[np.isclose(src_data, src_nodata, rtol=1e-3, atol=1e-5)] = np.nan
        src_data[src_data <= 0] = np.nan

        dst_data = np.full((target_height, target_width), np.nan, dtype=np.float32)

        reproject(
            source=src_data,
            destination=dst_data,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=target_transform,
            dst_crs=TARGET_CRS,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

        # Yeniden örnekleme sonrası oluşabilecek <= 0 değerleri temizle
        dst_data[dst_data <= 0] = np.nan
        return dst_data


def main():
    if not os.path.exists(SOLAR_INPUT):
        raise FileNotFoundError(f"Güneş verisi bulunamadı: '{SOLAR_INPUT}'")

    wind_path = resolve_wind_input()

    target_transform = from_bounds(
        MIN_LON, MIN_LAT, MAX_LON, MAX_LAT, TARGET_WIDTH, TARGET_HEIGHT
    )

    print(f"Muğla Bounding Box: [{MIN_LON}, {MIN_LAT}, {MAX_LON}, {MAX_LAT}]")
    print(f"Hedef CRS: {TARGET_CRS} | Hedef Matris Boyutu: {TARGET_HEIGHT}x{TARGET_WIDTH}")

    print("1/2 Güneş verisi (PVOUT) kesiliyor ve yeniden örnekleniyor...")
    solar_grid = clip_and_reproject(SOLAR_INPUT, target_transform, TARGET_WIDTH, TARGET_HEIGHT)

    print("2/2 Rüzgar verisi (100m m/s) kesiliyor ve yeniden örnekleniyor...")
    wind_grid = clip_and_reproject(wind_path, target_transform, TARGET_WIDTH, TARGET_HEIGHT)

    # Su/deniz yüzeylerinde tam tutarlılık için her iki katmanda ortak geçerli kara maskesi uygula
    common_invalid_mask = np.isnan(solar_grid) | np.isnan(wind_grid)
    solar_grid[common_invalid_mask] = np.nan
    wind_grid[common_invalid_mask] = np.nan

    profile = {
        "driver": "GTiff",
        "height": TARGET_HEIGHT,
        "width": TARGET_WIDTH,
        "count": 1,
        "dtype": "float32",
        "crs": TARGET_CRS,
        "transform": target_transform,
        "nodata": np.nan,
    }

    with rasterio.open(SOLAR_OUTPUT, "w", **profile) as dst:
        dst.write(solar_grid, 1)

    with rasterio.open(WIND_OUTPUT, "w", **profile) as dst:
        dst.write(wind_grid, 1)

    print("\n--- Ön İşleme Tamamlandı ---")
    print(
        f"{SOLAR_OUTPUT} -> Boyut: {solar_grid.shape}, "
        f"Min: {np.nanmin(solar_grid):.2f}, Max: {np.nanmax(solar_grid):.2f} kWh/kWp"
    )
    print(
        f"{WIND_OUTPUT}  -> Boyut: {wind_grid.shape}, "
        f"Min: {np.nanmin(wind_grid):.2f}, Max: {np.nanmax(wind_grid):.2f} m/s"
    )


if __name__ == "__main__":
    main()
