import os
import zipfile
import cdsapi

OUT_DIR = os.path.join("era5", "era5_30yr_monthly_cds")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_ZIP = os.path.join(OUT_DIR, "era5_monthly_1996_2025.zip")

# Muğla pilot bölgesi 0.25° sınırları: [North, West, South, East]
MUGLA_AREA = [37.75, 27.0, 36.0, 29.5]


def main():
    client = cdsapi.Client()
    request = {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": [
            "100m_u_component_of_wind",
            "100m_v_component_of_wind",
            "surface_solar_radiation_downwards",
        ],
        "year": [str(y) for y in range(1996, 2026)],
        "month": [f"{m:02d}" for m in range(1, 13)],
        "time": ["00:00"],
        "data_format": "netcdf",
        "download_format": "zip",
        "area": MUGLA_AREA,
    }

    print("Copernicus CDS'ten 30 Yıllık (1996–2025, 360 ay) resmi ERA5 aylık ortalamalar indiriliyor...")
    client.retrieve("reanalysis-era5-single-levels-monthly-means", request, OUT_ZIP)
    print(f"[TAMAM] İndirildi: {OUT_ZIP} ({os.path.getsize(OUT_ZIP)/1024:.1f} KB)")

    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        zf.extractall(OUT_DIR)
        print("Çıkarılan .nc dosyaları:", zf.namelist())


if __name__ == "__main__":
    main()
