import glob
import json
import os
import zipfile
import numpy as np
import pandas as pd
import netCDF4
import xarray as xr
import rasterio

ERA5_DIR = "era5"
OUTPUT_JSON = "mugla_era5_timeseries.json"
SOLAR_TIF = "mugla_solar.tif"
WIND_TIF = "mugla_wind.tif"

MONTH_NAMES_TR = {
    1: "Oca", 2: "Şub", 3: "Mar", 4: "Nis", 5: "May", 6: "Haz",
    7: "Tem", 8: "Ağu", 9: "Eyl", 10: "Eki", 11: "Kas", 12: "Ara",
}


def open_nc_unicode(path: str) -> xr.Dataset:
    """
    Windows'ta Türkçe karakter içeren dosya yollarında (ör. 'Masaüstü')
    netCDF4 C kütüphanesinin hata vermemesi için dosyayı bellekten açar.
    """
    with open(path, "rb") as f:
        raw = f.read()
    nc = netCDF4.Dataset(os.path.basename(path), memory=raw)
    return xr.open_dataset(xr.backends.NetCDF4DataStore(nc))


def extract_any_zips(base_dir: str):
    """era5/ klasörü içine atılmış .zip dosyaları varsa otomatik alt klasöre açar."""
    if not os.path.isdir(base_dir):
        return
    for zp in glob.glob(os.path.join(base_dir, "*.zip")):
        stem = os.path.splitext(os.path.basename(zp))[0]
        target = os.path.join(base_dir, stem)
        if not os.path.isdir(target):
            print(f"[ZIP] '{zp}' -> '{target}' içine çıkarılıyor...")
            os.makedirs(target, exist_ok=True)
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(target)


def discover_era5_datasets(base_dir: str):
    """era5/ altındaki tüm .nc dosyalarını tarayıp rüzgar (u100, v100) ve güneş (ssrd) setlerini birleştirir."""
    extract_any_zips(base_dir)
    nc_files = sorted(glob.glob(os.path.join(base_dir, "**", "*.nc"), recursive=True))
    if not nc_files:
        raise FileNotFoundError(
            f"'{base_dir}' klasöründe hiç .nc dosyası bulunamadı. ERA5 NetCDF dosyalarını bu klasöre ekleyin."
        )

    wind_datasets = []
    solar_datasets = []

    for path in nc_files:
        ds = open_nc_unicode(path)
        t_dim = "valid_time" if "valid_time" in ds.dims else "time"
        keep_coords = {t_dim, "latitude", "longitude"}
        extra_coords = [c for c in ds.coords if c not in keep_coords]
        if extra_coords:
            ds = ds.drop_vars(extra_coords, errors="ignore")
        vars_in_ds = set(ds.data_vars)
        if {"u100", "v100"}.issubset(vars_in_ds):
            wind_datasets.append(ds[["u100", "v100"]])
            print(f"  + Rüzgar (u100, v100) yüklendi: {path}")
        if "ssrd" in vars_in_ds:
            solar_datasets.append(ds[["ssrd"]])
            print(f"  + Güneş (ssrd) yüklendi:        {path}")

    if not wind_datasets or not solar_datasets:
        raise ValueError("Hem rüzgar (u100, v100) hem de güneş (ssrd) içeren ERA5 .nc dosyaları gereklidir.")

    time_dim = "valid_time" if "valid_time" in wind_datasets[0].dims else "time"

    ds_wind = xr.concat(wind_datasets, dim=time_dim).sortby(time_dim)
    _, unique_w_idx = np.unique(ds_wind[time_dim].values, return_index=True)
    ds_wind = ds_wind.isel({time_dim: unique_w_idx})

    ds_solar = xr.concat(solar_datasets, dim=time_dim).sortby(time_dim)
    _, unique_s_idx = np.unique(ds_solar[time_dim].values, return_index=True)
    ds_solar = ds_solar.isel({time_dim: unique_s_idx})

    # Ortak zaman aralığına hizala
    ds_merged = xr.merge([ds_wind, ds_solar], join="inner")
    return ds_merged, time_dim


def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """
    Székely, Rizzo & Bakirov (2007) Distance Correlation (dCor) hesabı [0, 1].
    Hem doğrusal hem de doğrusal olmayan (non-linear) istatistiksel bağımlılıkları yakalar.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    valid = (~np.isnan(x)) & (~np.isnan(y))
    x, y = x[valid], y[valid]
    n = x.size
    if n < 4:
        return 0.0

    a = np.abs(x[:, None] - x[None, :])
    b = np.abs(y[:, None] - y[None, :])

    A = a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()
    B = b - b.mean(axis=0, keepdims=True) - b.mean(axis=1, keepdims=True) + b.mean()

    dcov2_xy = float(np.mean(A * B))
    dcov2_xx = float(np.mean(A * A))
    dcov2_yy = float(np.mean(B * B))

    if dcov2_xx <= 1e-12 or dcov2_yy <= 1e-12 or dcov2_xy <= 0.0:
        return 0.0

    dcor_val = np.sqrt(dcov2_xy / np.sqrt(dcov2_xx * dcov2_yy))
    return float(np.clip(dcor_val, 0.0, 1.0))


def main():
    print("ERA5 NetCDF dosyaları taranıyor ve birleştiriliyor...")
    ds, time_dim = discover_era5_datasets(ERA5_DIR)

    # 100m Rüzgar Hızı: V_100 = sqrt(u100^2 + v100^2) [m/s]
    wind_speed_hourly = np.sqrt(ds["u100"] ** 2 + ds["v100"] ** 2)
    # Güneş Işınımı: ssrd [J/m^2] -> [kWh/m^2] (1 kWh = 3,600,000 J)
    solar_kwh_hourly = ds["ssrd"] / 3_600_000.0

    # Günlük özetler: Güneş günlük toplam (kWh/m2/gün), Rüzgar günlük ortalama (m/s)
    daily_solar = solar_kwh_hourly.resample({time_dim: "1D"}).sum()
    daily_wind = wind_speed_hourly.resample({time_dim: "1D"}).mean()

    # Aylık özetler: Günlük serilerin aylık ortalaması
    monthly_solar = daily_solar.resample({time_dim: "1ME"}).mean()
    monthly_wind = daily_wind.resample({time_dim: "1ME"}).mean()

    lats = [float(x) for x in ds["latitude"].values]
    lons = [float(x) for x in ds["longitude"].values]

    daily_times = pd.to_datetime(daily_solar[time_dim].values)
    monthly_times = pd.to_datetime(monthly_solar[time_dim].values)

    daily_dates = [d.strftime("%Y-%m-%d") for d in daily_times]
    month_labels = [f"{MONTH_NAMES_TR[m.month]} {m.year}" for m in monthly_times]

    cells = {}
    all_corrs = []
    all_dcors = []

    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            d_sol = daily_solar.values[:, i, j].astype(float)
            d_win = daily_wind.values[:, i, j].astype(float)
            m_sol = monthly_solar.values[:, i, j].astype(float)
            m_win = monthly_wind.values[:, i, j].astype(float)

            # Pearson korelasyon katsayısı (Doğrusal ilişki: -1 ile +1 arası)
            valid = (~np.isnan(d_sol)) & (~np.isnan(d_win))
            if np.sum(valid) > 5 and np.std(d_sol[valid]) > 0 and np.std(d_win[valid]) > 0:
                corr_daily = float(np.corrcoef(d_sol[valid], d_win[valid])[0, 1])
            else:
                corr_daily = 0.0

            valid_m = (~np.isnan(m_sol)) & (~np.isnan(m_win))
            if np.sum(valid_m) >= 3 and np.std(m_sol[valid_m]) > 0 and np.std(m_win[valid_m]) > 0:
                corr_monthly = float(np.corrcoef(m_sol[valid_m], m_win[valid_m])[0, 1])
            else:
                corr_monthly = corr_daily

            # Distance Correlation (dCor: Doğrusal + Doğrusal Olmayan bağımlılık: 0 ile 1 arası)
            dcor_daily = distance_correlation(d_sol, d_win)
            dcor_monthly = distance_correlation(m_sol, m_win)

            all_corrs.append(corr_daily)
            all_dcors.append(dcor_daily)

            sol_daily_mean = float(np.nanmean(d_sol))
            win_mean = float(np.nanmean(d_win))

            # Basit yıllık eşdeğer güneş ışınımı (GHI kWh/m2/yıl) ve tahmini PVOUT (PR ~ 0.78)
            est_annual_ghi = sol_daily_mean * 365.0
            est_annual_pvout = est_annual_ghi * 0.78

            key = f"{i}_{j}"
            cells[key] = {
                "lat": round(lat, 2),
                "lon": round(lon, 2),
                "daily_solar": [round(float(x), 2) for x in d_sol],
                "daily_wind": [round(float(x), 2) for x in d_win],
                "monthly_solar": [round(float(x), 2) for x in m_sol],
                "monthly_wind": [round(float(x), 2) for x in m_win],
                "summary": {
                    "solar_daily_mean_kwh_m2": round(sol_daily_mean, 2),
                    "solar_annual_ghi_kwh_m2": round(est_annual_ghi, 1),
                    "solar_est_pvout_kwh_kwp": round(est_annual_pvout, 1),
                    "wind_mean_ms": round(win_mean, 2),
                    "wind_max_daily_ms": round(float(np.nanmax(d_win)), 2),
                    "corr_daily": round(corr_daily, 3),
                    "corr_monthly": round(corr_monthly, 3),
                    "dcor_daily": round(dcor_daily, 3),
                    "dcor_monthly": round(dcor_monthly, 3),
                },
            }

    # Global Atlas doğrulama özeti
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

    era5_wind_overall = float(np.nanmean(daily_wind.values))
    era5_solar_overall = float(np.nanmean(daily_solar.values))
    validation["era5_wind_mean_ms"] = round(era5_wind_overall, 2)
    validation["era5_solar_daily_mean_kwh_m2"] = round(era5_solar_overall, 2)
    validation["era5_solar_est_pvout_mean"] = round(era5_solar_overall * 365.0 * 0.78, 1)

    output = {
        "metadata": {
            "source": "ECMWF ERA5 Reanalysis (Single Levels, 0.25° Grid)",
            "start_date": daily_dates[0],
            "end_date": daily_dates[-1],
            "num_days": len(daily_dates),
            "num_months": len(month_labels),
            "mean_daily_correlation": round(float(np.mean(all_corrs)), 3),
            "mean_daily_dcor": round(float(np.mean(all_dcors)), 3),
            "validation": validation,
        },
        "lats": lats,
        "lons": lons,
        "daily_dates": daily_dates,
        "month_labels": month_labels,
        "cells": cells,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, separators=(",", ":"))

    size_kb = os.path.getsize(OUTPUT_JSON) / 1024.0
    print("\n--- ERA5 Zaman Serisi Ön İşleme Tamamlandı ---")
    print(f"Çıktı Dosyası: {OUTPUT_JSON} ({size_kb:.1f} KB)")
    print(f"Tarih Aralığı: {daily_dates[0]} -> {daily_dates[-1]} ({len(daily_dates)} gün, {len(month_labels)} ay)")
    print(f"ERA5 100m Rüzgar Ort: {validation['era5_wind_mean_ms']} m/s | Global Wind Atlas Ort: {validation.get('global_atlas_wind_mean_ms', '-')} m/s")
    print(f"ERA5 Günlük Güneş Ort: {validation['era5_solar_daily_mean_kwh_m2']} kWh/m²/gün (Tahmini PVOUT: {validation['era5_solar_est_pvout_mean']} kWh/kWp)")
    print(f"Muğla Ortalama Günlük Pearson Korelasyon (r): {output['metadata']['mean_daily_correlation']}")
    print(f"Muğla Ortalama Günlük Distance Correlation (dCor): {output['metadata']['mean_daily_dcor']}")


if __name__ == "__main__":
    main()
