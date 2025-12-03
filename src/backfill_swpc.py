#!/usr/bin/env python3
"""
Backfill SWPC/NOAA historical data into data/raw/.

Downloads 1-minute resolution data for:
- Solar wind (plasma)
- Magnetic field (IMF Bz)
- Kp index
- OVATION aurora (optional, best-effort)

Usage:
  python src/backfill_swpc.py --start 2024-11-11 --end 2024-11-21
"""

import argparse
import datetime as dt
import json
import time
from pathlib import Path
from typing import Optional, List

import requests

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
LOG = BASE / "reports" / "backfill_log.txt"

RAW.mkdir(parents=True, exist_ok=True)
LOG.parent.mkdir(parents=True, exist_ok=True)


def log_message(msg: str):
    """Log message to file and console"""
    timestamp = dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    log_line = f"[{timestamp}] {msg}\n"
    
    with LOG.open("a") as f:
        f.write(log_line)
    print(msg)


def fetch_url(url: str, timeout: int = 30) -> Optional[dict]:
    """Fetch JSON from URL, return None on failure"""
    try:
        response = requests.get(url, timeout=timeout)
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        log_message(f"  ERROR fetching {url}: {e}")
    return None


def try_urls(urls: List[str]) -> Optional[dict]:
    """Try multiple URLs, return first successful response"""
    for url in urls:
        data = fetch_url(url)
        if data:
            return data
    return None


def get_mag_urls(day: dt.date) -> List[str]:
    """Generate possible URLs for magnetic field data"""
    ymd = day.strftime("%Y%m%d")
    y = day.strftime("%Y")
    
    return [
        # Most reliable: daily archives
        f"https://services.swpc.noaa.gov/json/dscovr/mag/{y}/{ymd}_mag_1m.json",
        # Alternative paths
        f"https://services.swpc.noaa.gov/products/solar-wind/mag-1-day.json?date={ymd}",
        # Older format
        f"https://services.swpc.noaa.gov/json/dscovr/observations/{y}/{ymd}_mag_1m.json",
    ]


def get_plasma_urls(day: dt.date) -> List[str]:
    """Generate possible URLs for solar wind plasma data"""
    ymd = day.strftime("%Y%m%d")
    y = day.strftime("%Y")
    
    return [
        f"https://services.swpc.noaa.gov/json/dscovr/plasma/{y}/{ymd}_plasma_1m.json",
        f"https://services.swpc.noaa.gov/products/solar-wind/plasma-1-day.json?date={ymd}",
        f"https://services.swpc.noaa.gov/json/dscovr/observations/{y}/{ymd}_plasma_1m.json",
    ]


def get_kp_urls(day: dt.date) -> List[str]:
    """Generate possible URLs for Kp index data"""
    ymd = day.strftime("%Y%m%d")
    y = day.strftime("%Y")
    
    return [
        # 1-minute estimated Kp (if available)
        f"https://services.swpc.noaa.gov/json/planetary_k_index/{y}/{ymd}_kp_1m.json",
        # 3-hour Kp (fallback)
        f"https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json",
    ]


def save_json(data: dict, filepath: Path):
    """Save JSON data to file"""
    with filepath.open("w") as f:
        json.dump(data, f)


def backfill_day(day: dt.date, skip_ovation: bool = False):
    """Backfill data for one day"""
    log_message(f"\n{'='*60}")
    log_message(f"Backfilling: {day}")
    log_message(f"{'='*60}")
    
    # Use end-of-day timestamp for filename consistency
    timestamp = dt.datetime.combine(day, dt.time(23, 59, 50), tzinfo=dt.timezone.utc)
    ts_str = timestamp.strftime("%Y%m%dT%H%M%SZ")
    
    # 1. Magnetic field (Bz)
    log_message("Fetching magnetic field data...")
    mag_data = try_urls(get_mag_urls(day))
    if mag_data:
        out_path = RAW / f"rtsw_mag_1m_{ts_str}.json"
        save_json(mag_data, out_path)
        log_message(f"  ✓ Saved: {out_path.name}")
    else:
        log_message(f"  ✗ No magnetic field data found for {day}")
    
    # 2. Solar wind plasma (Vx)
    log_message("Fetching plasma data...")
    plasma_data = try_urls(get_plasma_urls(day))
    if plasma_data:
        out_path = RAW / f"rtsw_wind_1m_{ts_str}.json"
        save_json(plasma_data, out_path)
        log_message(f"  ✓ Saved: {out_path.name}")
    else:
        log_message(f"  ✗ No plasma data found for {day}")
    
    # 3. Kp index
    log_message("Fetching Kp index...")
    kp_data = try_urls(get_kp_urls(day))
    if kp_data:
        out_path = RAW / f"kp_1m_{ts_str}.json"
        save_json(kp_data, out_path)
        log_message(f"  ✓ Saved: {out_path.name}")
    else:
        log_message(f"  ✗ No Kp data found for {day}")
    
    # 4. OVATION (optional, often not available historically)
    if not skip_ovation:
        log_message("Fetching OVATION data (best effort)...")
        ovation_url = "https://services.swpc.noaa.gov/json/ovation_aurora_latest.json"
        ovation_data = fetch_url(ovation_url)
        if ovation_data:
            out_path = RAW / f"ovation_latest_{ts_str}.json"
            save_json(ovation_data, out_path)
            log_message(f"  ✓ Saved: {out_path.name}")
        else:
            log_message(f"  ℹ OVATION not available (expected for historical dates)")
    
    log_message(f"Completed: {day}")


def daterange(start: dt.date, end: dt.date):
    """Generate dates from start to end (exclusive)"""
    current = start
    while current < end:
        yield current
        current += dt.timedelta(days=1)


def main():
    parser = argparse.ArgumentParser(
        description="Backfill NOAA SWPC historical data"
    )
    parser.add_argument(
        "--start",
        required=True,
        help="Start date (YYYY-MM-DD, inclusive)"
    )
    parser.add_argument(
        "--end",
        required=True,
        help="End date (YYYY-MM-DD, exclusive)"
    )
    parser.add_argument(
        "--skip-ovation",
        action="store_true",
        help="Skip OVATION aurora data (usually not available historically)"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Delay between requests in seconds (default: 1.0)"
    )
    
    args = parser.parse_args()
    
    # Parse dates
    try:
        start_date = dt.date.fromisoformat(args.start)
        end_date = dt.date.fromisoformat(args.end)
    except ValueError as e:
        print(f"Error parsing dates: {e}")
        print("Use format: YYYY-MM-DD")
        return 1
    
    if start_date >= end_date:
        print("Error: start date must be before end date")
        return 1
    
    # Start backfill
    log_message("\n" + "="*60)
    log_message("STARTING BACKFILL")
    log_message(f"Date range: {start_date} to {end_date} (exclusive)")
    log_message(f"Skip OVATION: {args.skip_ovation}")
    log_message("="*60)
    
    total_days = (end_date - start_date).days
    
    for i, day in enumerate(daterange(start_date, end_date), 1):
        log_message(f"\nProgress: {i}/{total_days}")
        backfill_day(day, skip_ovation=args.skip_ovation)
        
        # Rate limiting
        if i < total_days:
            time.sleep(args.delay)
    
    log_message("\n" + "="*60)
    log_message("BACKFILL COMPLETE")
    log_message("="*60)
    log_message(f"\nData saved to: {RAW}")
    log_message(f"Log saved to: {LOG}")
    
    return 0


if __name__ == "__main__":
    exit(main())