import os
import zipfile
import cdsapi

ERA5_DIR = "era5"
os.makedirs(ERA5_DIR, exist_ok=True)

# Muğla pilot bölgesi için 0.25° katları: [North, West, South, East]
MUGLA_AREA = [37.75, 27.0, 36.0, 29.5]

CHUNKS = [
    ("2025_q3_tem_eyl", "2025", ["07", "08", "09"]),
    ("2025_q4_eki_ara", "2025", ["10", "11", "12"]),
]


def download_chunk(client, name: str, year: str, months: list[str]):
    out_zip = os.path.join(ERA5_DIR, f"era5_{name}.zip")
    extract_dir = os.path.join(ERA5_DIR, name)

    if os.path.isdir(extract_dir) and any(f.endswith(".nc") for f in os.listdir(extract_dir)):
        print(f"[ATLA] '{extract_dir}' zaten mevcut.")
        return

    print(f"\n[İNDİRİLİYOR] {name} ({year} / Aylar: {', '.join(months)})...")
    request = {
        "product_type": ["reanalysis"],
        "variable": [
            "100m_u_component_of_wind",
            "100m_v_component_of_wind",
            "surface_solar_radiation_downwards",
        ],
        "year": [year],
        "month": months,
        "day": [f"{d:02d}" for d in range(1, 32)],
        "time": [f"{h:02d}:00" for h in range(24)],
        "data_format": "netcdf",
        "download_format": "zip",
        "area": MUGLA_AREA,
    }

    client.retrieve("reanalysis-era5-single-levels", request, out_zip)
    print(f"[TAMAM] '{out_zip}' indirildi, '{extract_dir}' içine çıkarılıyor...")
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(out_zip, "r") as zf:
        zf.extractall(extract_dir)


def main():
    client = cdsapi.Client()
    for name, year, months in CHUNKS:
        download_chunk(client, name, year, months)
    print("\nTüm ERA5 parçaları başarıyla indirildi ve çıkarıldı!")


if __name__ == "__main__":
    main()
