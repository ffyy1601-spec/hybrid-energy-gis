import glob
import json
import os
import numpy as np
import pandas as pd
import netCDF4
import xarray as xr
import rasterio

try:
    import dcor as dcor_lib
except ImportError:
    dcor_lib = None

ERA5_DIR = "era5"
ERA5_30YR_MONTHLY_DIR = os.path.join("era5", "era5_30yr_monthly_cds")
ERA5_30YR_DAILY_DIR = os.path.join("era5", "era5_30yr_daily")
OUTPUT_JSON = "mugla_era5_timeseries.json"
SOLAR_TIF = "mugla_solar.tif"
WIND_TIF = "mugla_wind.tif"

MONTH_NAMES_TR = {
    1: "Oca", 2: "Şub", 3: "Mar", 4: "Nis", 5: "May", 6: "Haz",
    7: "Tem", 8: "Ağu", 9: "Eyl", 10: "Eki", 11: "Kas", 12: "Ara",
}


def open_nc_unicode(path: str) -> xr.Dataset:
    """Windows Unicode dosya yolu uyumlu bellek içi NetCDF4 okuyucu."""
    with open(path, "rb") as f:
        raw = f.read()
    nc = netCDF4.Dataset(os.path.basename(path), memory=raw)
    return xr.open_dataset(xr.backends.NetCDF4DataStore(nc))


def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Székely, Rizzo & Bakirov (2007) Distance Correlation (dCor) hesabı [0, 1]."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    valid = (~np.isnan(x)) & (~np.isnan(y))
    x, y = x[valid], y[valid]
    n = x.size
    if n < 4 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0

    if dcor_lib is not None:
        return float(np.clip(float(dcor_lib.distance_correlation(x, y)), 0.0, 1.0))

    a = np.abs(x[:, None] - x[None, :])
    b = np.abs(y[:, None] - y[None, :])
    A = a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()
    B = b - b.mean(axis=0, keepdims=True) - b.mean(axis=1, keepdims=True) + b.mean()
    dcov2_xy = float(np.mean(A * B))
    dcov2_xx = float(np.mean(A * A))
    dcov2_yy = float(np.mean(B * B))
    if dcov2_xx <= 1e-12 or dcov2_yy <= 1e-12 or dcov2_xy <= 0.0:
        return 0.0
    return float(np.clip(np.sqrt(dcov2_xy / np.sqrt(dcov2_xx * dcov2_yy)), 0.0, 1.0))


def load_2025_hourly_as_daily():
    """2025 tam yıl saatlik ERA5 .nc dosyalarından 365 günlük güneş ve 100m skaler rüzgarı üretir."""
    subfolders = [os.path.join(ERA5_DIR, "ilk6ay"), os.path.join(ERA5_DIR, "son6ay")]
    wind_ds, solar_ds = [], []
    for folder in subfolders:
        if not os.path.isdir(folder):
            continue
        for path in sorted(glob.glob(os.path.join(folder, "*.nc"))):
            ds = open_nc_unicode(path)
            t_dim = "valid_time" if "valid_time" in ds.dims else "time"
            extra = [c for c in ds.coords if c not in {t_dim, "latitude", "longitude"}]
            if extra:
                ds = ds.drop_vars(extra, errors="ignore")
            vs = set(ds.data_vars)
            if {"u100", "v100"}.issubset(vs):
                wind_ds.append(ds[["u100", "v100"]])
            if "ssrd" in vs:
                solar_ds.append(ds[["ssrd"]])

    if not wind_ds or not solar_ds:
        return None

    t_dim = "valid_time" if "valid_time" in wind_ds[0].dims else "time"
    ds_w = xr.concat(wind_ds, dim=t_dim).sortby(t_dim)
    _, uw = np.unique(ds_w[t_dim].values, return_index=True)
    ds_w = ds_w.isel({t_dim: uw})

    ds_s = xr.concat(solar_ds, dim=t_dim).sortby(t_dim)
    _, us = np.unique(ds_s[t_dim].values, return_index=True)
    ds_s = ds_s.isel({t_dim: us})

    ds_m = xr.merge([ds_w, ds_s], join="inner")
    ws_daily = np.sqrt(ds_m["u100"] ** 2 + ds_m["v100"] ** 2).resample({t_dim: "1D"}).mean()
    sol_daily = (ds_m["ssrd"] / 3_600_000.0).resample({t_dim: "1D"}).sum()
    return xr.Dataset({"solar_kwh_m2_day": sol_daily, "wind_100m_ms": ws_daily}).rename({t_dim: "time"})


def load_all_100m_daily_wind():
    """
    1996–2024 günlük 100m skaler rüzgar NetCDF dosyaları + 2025 saatlik->günlük 100m skaler rüzgarı
    birleştirerek tüm 30 yıllık (1996–2025, 10.958 gün) gerçek 100m rüzgar serisini döndürür.
    """
    wind_parts = []
    for p in sorted(glob.glob(os.path.join(ERA5_30YR_DAILY_DIR, "*.nc"))):
        ds = open_nc_unicode(p)
        if "wind_100m_ms" in ds.data_vars:
            wind_parts.append(ds[["wind_100m_ms"]])
            print(f"  + 100m Skaler Rüzgar yüklendi: {p} ({ds.sizes['time']} gün)")

    ds_2025 = load_2025_hourly_as_daily()
    if ds_2025 is not None:
        wind_parts.append(ds_2025[["wind_100m_ms"]])
        print(f"  + 2025 100m Skaler Rüzgar eklendi: ({ds_2025.sizes['time']} gün)")

    ds_w_all = xr.concat(wind_parts, dim="time").sortby("time")
    _, u_idx = np.unique(ds_w_all["time"].values, return_index=True)
    ds_w_all = ds_w_all.isel(time=u_idx)
    return ds_w_all, ds_2025


def main():
    ssrd_nc = os.path.join(ERA5_30YR_MONTHLY_DIR, "data_stream-moda_stepType-avgad.nc")
    if not os.path.exists(ssrd_nc):
        raise FileNotFoundError(f"30 yıllık Copernicus CDS güneş verisi bulunamadı: {ssrd_nc}")

    print("1/4 Resmi Copernicus CDS 30 yıllık (1996–2025) güneş verisi yükleniyor...")
    ds_s = open_nc_unicode(ssrd_nc)
    t_dim_s = "valid_time" if "valid_time" in ds_s.dims else "time"
    times_s = pd.to_datetime(ds_s[t_dim_s].values)
    ym_s_map = {t.strftime("%Y-%m"): idx for idx, t in enumerate(times_s)}
    solar_360m_raw = (ds_s["ssrd"].values.astype(np.float64)) / 3_600_000.0  # kWh/m²/gün

    lats = [float(x) for x in ds_s["latitude"].values]
    lons = [float(x) for x in ds_s["longitude"].values]

    print("2/4 30 yıllık (1996–2025) gerçek 100m skaler günlük rüzgar dosyaları birleştiriliyor...")
    ds_w_daily, ds_2025 = load_all_100m_daily_wind()
    total_wind_days = int(ds_w_daily.sizes["time"])
    ds_w_monthly = ds_w_daily["wind_100m_ms"].resample(time="1ME").mean()
    times_w = pd.to_datetime(ds_w_monthly["time"].values)

    # Ortak 360 ayı hizala (1996-01 .. 2025-12)
    aligned_dates = []
    aligned_solar = []
    aligned_wind = []
    for idx_w, tw in enumerate(times_w):
        ym = tw.strftime("%Y-%m")
        if ym in ym_s_map:
            aligned_dates.append(tw)
            aligned_solar.append(solar_360m_raw[ym_s_map[ym]])
            aligned_wind.append(ds_w_monthly.values[idx_w].astype(np.float64))

    aligned_dates = pd.DatetimeIndex(aligned_dates)
    solar_arr = np.stack(aligned_solar, axis=0)  # (N_months, 8, 11)
    wind_arr = np.stack(aligned_wind, axis=0)    # (N_months, 8, 11)

    years_arr = aligned_dates.year.values
    months_arr = aligned_dates.month.values
    years_unique = sorted(aligned_dates.year.unique().tolist())
    num_years = len(years_unique)
    start_year, end_year = years_unique[0], years_unique[-1]

    # 30 yıllık maksimum günlük rüzgar hızı (her hücre için 10.958 gün üzerinden!)
    w_daily_max_grid = np.nanmax(ds_w_daily["wind_100m_ms"].values, axis=0)

    # 2025 365 günlük dilim (web'de günlük & scatter plot için)
    daily_dates_recent = [d.strftime("%Y-%m-%d") for d in pd.to_datetime(ds_2025["time"].values)]
    d_sol_2025 = ds_2025["solar_kwh_m2_day"].values.astype(np.float64)
    d_win_2025 = ds_2025["wind_100m_ms"].values.astype(np.float64)

    print(
        f"3/4 88 hücre için {num_years} yıllık ({start_year}–{end_year}, {len(aligned_dates)} ay, "
        f"{total_wind_days} gün) klimatoloji, Pearson r ve dCor hesaplanıyor..."
    )
    month_labels = [f"{MONTH_NAMES_TR[m]} ({num_years}Y Ort.)" for m in range(1, 13)]
    cells = {}
    all_corrs = []
    all_dcors = []

    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            s_m = solar_arr[:, i, j]
            w_m = wind_arr[:, i, j]

            m_sol = [round(float(np.nanmean(s_m[months_arr == m])), 2) for m in range(1, 13)]
            m_win = [round(float(np.nanmean(w_m[months_arr == m])), 2) for m in range(1, 13)]

            y_sol = [round(float(np.nanmean(s_m[years_arr == yr])), 2) for yr in years_unique]
            y_win = [round(float(np.nanmean(w_m[years_arr == yr])), 2) for yr in years_unique]

            d_sol_rec = [round(float(x), 2) for x in d_sol_2025[:, i, j]]
            d_win_rec = [round(float(x), 2) for x in d_win_2025[:, i, j]]

            valid = (~np.isnan(s_m)) & (~np.isnan(w_m))
            if np.sum(valid) > 10 and np.std(s_m[valid]) > 0 and np.std(w_m[valid]) > 0:
                corr_val = float(np.corrcoef(s_m[valid], w_m[valid])[0, 1])
            else:
                corr_val = 0.0
            dcor_val = distance_correlation(s_m, w_m)

            all_corrs.append(corr_val)
            all_dcors.append(dcor_val)

            sol_daily_mean = float(np.nanmean(s_m))
            win_mean = float(np.nanmean(w_m))
            est_annual_ghi = sol_daily_mean * 365.25
            est_annual_pvout = est_annual_ghi * 0.78

            cells[f"{i}_{j}"] = {
                "lat": round(lat, 2),
                "lon": round(lon, 2),
                "daily_solar": d_sol_rec,
                "daily_wind": d_win_rec,
                "monthly_solar": m_sol,
                "monthly_wind": m_win,
                "yearly_solar": y_sol,
                "yearly_wind": y_win,
                "summary": {
                    "solar_daily_mean_kwh_m2": round(sol_daily_mean, 2),
                    "solar_annual_ghi_kwh_m2": round(est_annual_ghi, 1),
                    "solar_est_pvout_kwh_kwp": round(est_annual_pvout, 1),
                    "wind_mean_ms": round(win_mean, 2),
                    "wind_max_daily_ms": round(float(w_daily_max_grid[i, j]), 2),
                    "corr_daily": round(corr_val, 3),
                    "corr_monthly": round(corr_val, 3),
                    "dcor_daily": round(dcor_val, 3),
                    "dcor_monthly": round(dcor_val, 3),
                },
            }

    print("4/4 Global Atlas çapraz doğrulaması ve JSON çıktısı kaydediliyor...")
    validation = {}
    if os.path.exists(SOLAR_TIF) and os.path.exists(WIND_TIF):
        with rasterio.open(SOLAR_TIF) as s_src, rasterio.open(WIND_TIF) as w_src:
            s_arr = s_src.read(1).astype(np.float32)
            w_arr = w_src.read(1).astype(np.float32)
            s_arr[s_arr <= 0] = np.nan
            w_arr[w_arr <= 0] = np.nan
            validation = {
                "global_atlas_wind_mean_ms": round(float(np.nanmean(w_arr)), 2),
                "global_atlas_solar_pvout_mean": round(float(np.nanmean(s_arr)), 1),
            }

    era5_wind_30y = float(np.nanmean(wind_arr))
    era5_solar_30y = float(np.nanmean(solar_arr))
    validation["era5_wind_mean_ms"] = round(era5_wind_30y, 2)
    validation["era5_solar_daily_mean_kwh_m2"] = round(era5_solar_30y, 2)
    validation["era5_solar_est_pvout_mean"] = round(era5_solar_30y * 365.25 * 0.78, 1)

    output = {
        "metadata": {
            "source": f"ECMWF ERA5 Reanalysis ({num_years}-Yıllık WMO İklim Normali, {start_year}–{end_year}, 0.25° Grid)",
            "start_date": f"{start_year}-01-01",
            "end_date": f"{end_year}-12-31",
            "num_years": num_years,
            "num_days": total_wind_days,
            "num_months": int(len(aligned_dates)),
            "recent_year": int(end_year),
            "mean_daily_correlation": round(float(np.mean(all_corrs)), 3),
            "mean_daily_dcor": round(float(np.mean(all_dcors)), 3),
            "validation": validation,
        },
        "lats": lats,
        "lons": lons,
        "years": [int(y) for y in years_unique],
        "daily_dates": daily_dates_recent,
        "month_labels": month_labels,
        "cells": cells,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, separators=(",", ":"))

    size_kb = os.path.getsize(OUTPUT_JSON) / 1024.0
    print("\n=== ERA5 30 YILLIK (1996–2025) ÖN İŞLEME TAMAMLANDI ===")
    print(f"Çıktı Dosyası: {OUTPUT_JSON} ({size_kb:.1f} KB)")
    print(f"Dönem: {start_year}–{end_year} ({num_years} yıl, {len(aligned_dates)} ay, {total_wind_days} gün)")
    print(f"ERA5 30Y 100m Rüzgar Ort: {validation['era5_wind_mean_ms']} m/s | Global Wind Atlas Ort: {validation.get('global_atlas_wind_mean_ms', '-')} m/s")
    print(f"ERA5 30Y Günlük Güneş Ort: {validation['era5_solar_daily_mean_kwh_m2']} kWh/m²/gün (Tahmini PVOUT: {validation['era5_solar_est_pvout_mean']} kWh/kWp)")
    print(f"Muğla 30Y Ort. Pearson r: {output['metadata']['mean_daily_correlation']}")
    print(f"Muğla 30Y Ort. Distance Correlation (dCor): {output['metadata']['mean_daily_dcor']}")


if __name__ == "__main__":
    main()
