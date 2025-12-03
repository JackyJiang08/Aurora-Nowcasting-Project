#!/usr/bin/env python3
"""
Log aurora observations for final test set.
Usage: python src/log_observation.py
"""
import pathlib
import datetime as dt
import csv
import sys

BASE = pathlib.Path(__file__).resolve().parents[1]
OBS_CSV = BASE / "data" / "observations.csv"
OBS_CSV.parent.mkdir(parents=True, exist_ok=True)

def log_observation():
    """Interactive observation logger"""
    print("\n" + "="*50)
    print("🌌 Aurora Observation Logger")
    print("="*50)
    
    now_utc = dt.datetime.utcnow()
    print(f"Current UTC: {now_utc.strftime('%Y-%m-%d %H:%M')}")
    print(f"Local time (CST): {now_utc.strftime('%Y-%m-%d %H:%M')} - 6h")
    print()
    
    # === Time ===
    date = input("📅 Date (YYYY-MM-DD) [today]: ").strip()
    if not date:
        date = now_utc.strftime("%Y-%m-%d")
    
    time_start = input("⏰ Start time (HH:MM UTC) [now]: ").strip()
    if not time_start:
        time_start = now_utc.strftime("%H:%M")
    
    time_end = input("⏰ End time (HH:MM UTC) [+15min]: ").strip()
    if not time_end:
        t_start = dt.datetime.strptime(f"{date} {time_start}", "%Y-%m-%d %H:%M")
        t_end = t_start + dt.timedelta(minutes=15)
        time_end = t_end.strftime("%H:%M")
    
    start_utc = f"{date}T{time_start}:00"
    end_utc = f"{date}T{time_end}:00"
    
    # === Visibility ===
    print("\n🔭 Aurora Visibility:")
    visible = input("   Naked-eye visible? (y/n): ").strip().lower()
    while visible not in ['y', 'n', 'yes', 'no']:
        visible = input("   Please enter y or n: ").strip().lower()
    y = 1 if visible in ['y', 'yes'] else 0
    
    # === Confidence ===
    confidence = input("   Your confidence (1-5): ").strip()
    while not confidence.isdigit() or int(confidence) not in range(1, 6):
        confidence = input("   Please enter 1-5: ").strip()
    
    # === Weather conditions ===
    print("\n☁️ Weather Conditions:")
    cloud = input("   Cloud cover (0=clear, 1=overcast) [0]: ").strip() or "0"
    try:
        cloud = str(float(cloud))
    except ValueError:
        cloud = "0"
    
    moon = input("   Moon visible? (y/n): ").strip().lower()
    moon = "1" if moon in ['y', 'yes'] else "0"
    
    # === Location & notes ===
    location = input("\n📍 Location [UIUC campus]: ").strip() or "UIUC campus"
    notes = input("📝 Additional notes: ").strip()
    
    # === Confirm ===
    print("\n" + "-"*50)
    print("SUMMARY:")
    print(f"  Time:     {start_utc} → {end_utc}")
    print(f"  Visible:  {'✅ YES' if y else '❌ NO'}")
    print(f"  Confidence: {confidence}/5")
    print(f"  Cloud:    {cloud}")
    print(f"  Moon:     {'🌕 Yes' if moon=='1' else '🌑 No'}")
    print(f"  Location: {location}")
    if notes:
        print(f"  Notes:    {notes}")
    print("-"*50)
    
    confirm = input("\nSave this observation? (y/n): ").strip().lower()
    if confirm not in ['y', 'yes']:
        print("❌ Cancelled.")
        return
    
    # === Write to CSV ===
    file_exists = OBS_CSV.exists()
    with open(OBS_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "start_utc", "end_utc", "y", "confidence", 
                "cloud", "moon", "location", "notes"
            ])
        writer.writerow([
            start_utc, end_utc, y, confidence, 
            cloud, moon, location, notes
        ])
    
    print(f"\n✅ Saved to {OBS_CSV}")
    print(f"   Total observations: {sum(1 for _ in open(OBS_CSV)) - 1}")

def view_observations():
    """View all logged observations"""
    if not OBS_CSV.exists():
        print("No observations yet.")
        return
    
    import pandas as pd
    df = pd.read_csv(OBS_CSV)
    print("\n" + "="*50)
    print(f"📊 All Observations ({len(df)} total)")
    print("="*50)
    print(df.to_string(index=False))
    print("\nPositive (visible): ", df['y'].sum())
    print("Negative (not visible): ", len(df) - df['y'].sum())

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true", help="View all observations")
    args = ap.parse_args()
    
    try:
        if args.view:
            view_observations()
        else:
            log_observation()
    except KeyboardInterrupt:
        print("\n\n❌ Cancelled.")
        sys.exit(0)