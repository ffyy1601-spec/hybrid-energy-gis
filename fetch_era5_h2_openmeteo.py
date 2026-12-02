import os
import time
import urllib.request
import urllib.parse
import json
import numpy as np
import pandas as pd
import netCDF4

OUTPUT_DIR = os.path.join("era5", "son6ay")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# İlk 6 ay Copernicus ERA5 .nc dosyasıyla birebir aynı 0.25° ızgara
LATS = [37.75, 37.5, 37.25, 37.0, 36.75, 36.5, 36.25, 36.0]
LONS = [27.0, 27.25, 27.5, 27.75, 28.0, 28.25, 28.5, 28.75, 29.0, 29.25, 29.5]

START_DATE = "2025-07-01"
END_DATE = "2025-12-31"


def fetch_batch(coords):
    """Open-Meteo Archive API (models=era5) üzerinden toplu koordinat verisi çeker."""
    lat_str = ",".join(str(c[0]) for c in coords)
    lon_str = ",".join(str(c[1]) for c in coords)
    params = urllib.parse.urlencode(
        {
            "latitude": lat_str,
            "longitude": lon_str,
            "start_date": START_DATE,
            "end_date": END_DATE,
            "hourly": "wind_speed_100m,wind_direction_100m,shortwave_radiation",
            "wind_speed_unit": "ms",
            "models": "era5",
            "timezone": "UTC",
        }
    )
    url = f"https://archive-api.open-meteo.com/v1/archive?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mugla-Hybrid-GIS/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if isinstance(data, dict):
        return [data]
    return data


def save_netcdf_unicode(path: str, times_unix: np.ndarray, lats: list, lons: list, arrays: dict):
    """Windows Unicode dosya yolu (Masaüstü) uyumlu NetCDF4 yazıcı."""
    nc = netCDF4.Dataset("inmemory.nc", mode="w", memory=1024 * 1024, format="NETCDF4")
    nc.createDimension("valid_time", len(times_unix))
    nc.createDimension("latitude", len(lats))
    nc.createDimension("longitude", len(lons))

    vt = nc.createVariable("valid_time", "i8", ("valid_time",))
    vt.units = "seconds since 1970-01-01"
    vt.calendar = "proleptic_gregorian"
    vt[:] = times_unix

    vlat = nc.createVariable("latitude", "f4", ("latitude",))
    vlat.units = "degrees_north"
    vlat[:] = np.array(lats, dtype=np.float32)

    vlon = nc.createVariable("longitude", "f4", ("longitude",))
    vlon.units = "degrees_east"
    vlon[:] = np.array(lons, dtype=np.float32)

    for name, (arr, units) in arrays.items():
        var = nc.createVariable(name, "f4", ("valid_time", "latitude", "longitude"), zlib=True)
        var.units = units
        var[:] = arr.astype(np.float32)

    raw_bytes = nc.close()
    with open(path, "wb") as f:
        f.write(raw_bytes)


def main():
    all_coords = [(lat, lon) for lat in LATS for lon in LONS]
    n_lat, n_lon = len(LATS), len(LONS)
    print(f"Open-Meteo ECMWF ERA5 arşivinden {START_DATE} -> {END_DATE} için {len(all_coords)} hücre çekiliyor...")

    # 88 hücreyi 4 küçük parti (22'şer hücre) halinde çek
    batch_size = 22
    results = []
    for idx in range(0, len(all_coords), batch_size):
        batch = all_coords[idx : idx + batch_size]
        print(f"  Parti {idx // batch_size + 1}/{(len(all_coords) + batch_size - 1) // batch_size} çekiliyor ({len(batch)} hücre)...")
        results.extend(fetch_batch(batch))
        time.sleep(0.4)

    time_strings = results[0]["hourly"]["time"]
    dt_index = pd.to_datetime(time_strings, utc=True)
    times_unix = (dt_index.view("int64") // 10**9).astype(np.int64)
    n_t = len(times_unix)

    u100 = np.zeros((n_t, n_lat, n_lon), dtype=np.float32)
    v100 = np.zeros((n_t, n_lat, n_lon), dtype=np.float32)
    ssrd = np.zeros((n_t, n_lat, n_lon), dtype=np.float32)

    for flat_idx, item in enumerate(results):
        i = flat_idx // n_lon
        j = flat_idx % n_lon
        ws = np.array(item["hourly"]["wind_speed_100m"], dtype=np.float32)
        wd = np.array(item["hourly"]["wind_direction_100m"], dtype=np.float32)
        rad_wm2 = np.array(item["hourly"]["shortwave_radiation"], dtype=np.float32)

        ws = np.nan_to_num(ws, nan=0.0)
        wd = np.nan_to_num(wd, nan=0.0)
        rad_wm2 = np.nan_to_num(rad_wm2, nan=0.0)

        rad_dir = np.deg2rad(wd)
        u100[:, i, j] = -ws * np.sin(rad_dir)
        v100[:, i, j] = -ws * np.cos(rad_dir)
        # W/m² -> J/m² (saatlik birikimli: * 3600)
        ssrd[:, i, j] = rad_wm2 * 3600.0

    instant_path = os.path.join(OUTPUT_DIR, "data_stream-oper_stepType-instant.nc")
    accum_path = os.path.join(OUTPUT_DIR, "data_stream-oper_stepType-accum.nc")

    save_netcdf_unicode(
        instant_path,
        times_unix,
        LATS,
        LONS,
        {"u100": (u100, "m s**-1"), "v100": (v100, "m s**-1")},
    )
    save_netcdf_unicode(
        accum_path,
        times_unix,
        LATS,
        LONS,
        {"ssrd": (ssrd, "J m**-2")},
    )

    print(f"\n[TAMAM] {n_t} saatlik ERA5 verisi NetCDF4 olarak kaydedildi:")
    print(f"  - {instant_path}")
    print(f"  - {accum_path}")


if __name__ == "__main__":
    main()
