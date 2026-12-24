import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd
import netCDF4

OUTPUT_DIR = os.path.join("era5", "era5_30yr_daily")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Muğla 0.25° ERA5 ızgarası (8 x 11 = 88 hücre)
LATS = [37.75, 37.5, 37.25, 37.0, 36.75, 36.5, 36.25, 36.0]
LONS = [27.0, 27.25, 27.5, 27.75, 28.0, 28.25, 28.5, 28.75, 29.0, 29.25, 29.5]

# 30 yıllık WMO İklim Normali (1996–2025): 6 adet 5'er yıllık parça
CHUNKS = [
    ("1996_2000", "1996-01-01", "2000-12-31"),
    ("2001_2005", "2001-01-01", "2005-12-31"),
    ("2006_2010", "2006-01-01", "2010-12-31"),
    ("2011_2015", "2011-01-01", "2015-12-31"),
    ("2016_2020", "2016-01-01", "2020-12-31"),
    ("2021_2025", "2021-01-01", "2025-12-31"),
]


def fetch_batch(coords, start_date: str, end_date: str, max_retries: int = 8):
    """Open-Meteo ECMWF ERA5 günlük özet API'sinden hız-limiti (429) uyumlu toplu veri çeker."""
    lat_str = ",".join(str(c[0]) for c in coords)
    lon_str = ",".join(str(c[1]) for c in coords)
    params = urllib.parse.urlencode(
        {
            "latitude": lat_str,
            "longitude": lon_str,
            "start_date": start_date,
            "end_date": end_date,
            "daily": "shortwave_radiation_sum,wind_speed_100m_mean",
            "wind_speed_unit": "ms",
            "models": "era5",
            "timezone": "UTC",
        }
    )
    url = f"https://archive-api.open-meteo.com/v1/archive?{params}"

    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mugla-Hybrid-GIS-30yr/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return [data] if isinstance(data, dict) else data
        except urllib.error.HTTPError as e:
            wait_s = 65 if e.code == 429 else 5 * attempt
            print(f"    [HTTP {e.code}] Deneme {attempt}/{max_retries}, {wait_s}s bekleniyor...", flush=True)
            time.sleep(wait_s)
        except Exception as e:
            wait_s = 10 * attempt
            print(f"    [UYARI] {e} — Deneme {attempt}/{max_retries}, {wait_s}s bekleniyor...", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Veri çekilemedi: {start_date}..{end_date}")


def save_daily_netcdf(path: str, dates_unix: np.ndarray, solar_kwh: np.ndarray, wind_ms: np.ndarray):
    """Windows Unicode yol uyumlu NetCDF4 yazıcı."""
    nc = netCDF4.Dataset("inmemory.nc", mode="w", memory=512 * 1024, format="NETCDF4")
    nc.createDimension("time", len(dates_unix))
    nc.createDimension("latitude", len(LATS))
    nc.createDimension("longitude", len(LONS))

    vt = nc.createVariable("time", "i8", ("time",))
    vt.units = "seconds since 1970-01-01"
    vt.calendar = "proleptic_gregorian"
    vt[:] = dates_unix

    vlat = nc.createVariable("latitude", "f4", ("latitude",))
    vlat.units = "degrees_north"
    vlat[:] = np.array(LATS, dtype=np.float32)

    vlon = nc.createVariable("longitude", "f4", ("longitude",))
    vlon.units = "degrees_east"
    vlon[:] = np.array(LONS, dtype=np.float32)

    vs = nc.createVariable("solar_kwh_m2_day", "f4", ("time", "latitude", "longitude"), zlib=True)
    vs.units = "kWh m**-2 day**-1"
    vs[:] = solar_kwh.astype(np.float32)

    vw = nc.createVariable("wind_100m_ms", "f4", ("time", "latitude", "longitude"), zlib=True)
    vw.units = "m s**-1"
    vw[:] = wind_ms.astype(np.float32)

    raw_bytes = nc.close()
    with open(path, "wb") as f:
        f.write(raw_bytes)


def main():
    all_coords = [(lat, lon) for lat in LATS for lon in LONS]
    n_lat, n_lon = len(LATS), len(LONS)
    batch_size = 22  # 88 hücre = 4 parti / 5 yıllık parça

    for tag, start_date, end_date in CHUNKS:
        out_nc = os.path.join(OUTPUT_DIR, f"era5_daily_{tag}.nc")
        if os.path.exists(out_nc) and os.path.getsize(out_nc) > 10000:
            print(f"[ATLA] '{out_nc}' zaten mevcut.")
            continue

        print(f"\n[ÇEKİLİYOR] {tag} ({start_date} -> {end_date})...")
        results = []
        for idx in range(0, len(all_coords), batch_size):
            batch = all_coords[idx : idx + batch_size]
            print(f"  Parti {idx // batch_size + 1}/4 ({len(batch)} hücre)...", flush=True)
            results.extend(fetch_batch(batch, start_date, end_date))
            time.sleep(5.0)

        date_strings = results[0]["daily"]["time"]
        dt_index = pd.to_datetime(date_strings, utc=True)
        dates_unix = (dt_index.view("int64") // 10**9).astype(np.int64)
        n_t = len(dates_unix)

        solar_kwh = np.zeros((n_t, n_lat, n_lon), dtype=np.float32)
        wind_ms = np.zeros((n_t, n_lat, n_lon), dtype=np.float32)

        for flat_idx, item in enumerate(results):
            i = flat_idx // n_lon
            j = flat_idx % n_lon
            # shortwave_radiation_sum: MJ/m²/day -> kWh/m²/day (÷ 3.6)
            sol_mj = np.array(item["daily"]["shortwave_radiation_sum"], dtype=np.float32)
            win = np.array(item["daily"]["wind_speed_100m_mean"], dtype=np.float32)
            solar_kwh[:, i, j] = np.nan_to_num(sol_mj, nan=0.0) / 3.6
            wind_ms[:, i, j] = np.nan_to_num(win, nan=0.0)

        save_daily_netcdf(out_nc, dates_unix, solar_kwh, wind_ms)
        print(f"[KAYDEDİLDİ] {out_nc} ({n_t} gün, {os.path.getsize(out_nc)/1024:.1f} KB)", flush=True)
        time.sleep(1.5)

    print("\nTüm 30 yıllık (1996–2025) günlük ERA5 NetCDF dosyaları hazır!")


if __name__ == "__main__":
    main()
