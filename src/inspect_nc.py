import requests
import xarray as xr
import os

# Create temp dir
os.makedirs("temp_nc", exist_ok=True)

# URLs from the listing I saw earlier
mag_url = "https://www.ngdc.noaa.gov/dscovr/data/2025/01/oe_m1m_dscovr_s20250101000000_e20250101235959_p20250102020105_pub.nc.gz"
# Need to find a valid f1m URL from the listing or guess
# From listing earlier: oe_f1m_dscovr_s20250101000000_e20250101235959_p20250102020525_pub.nc.gz
flux_url = "https://www.ngdc.noaa.gov/dscovr/data/2025/01/oe_f1m_dscovr_s20250101000000_e20250101235959_p20250102020525_pub.nc.gz"

def inspect(url, name):
    local_path = f"temp_nc/{name}"
    if not os.path.exists(local_path):
        print(f"Downloading {name}...")
        r = requests.get(url)
        with open(local_path, "wb") as f:
            f.write(r.content)
    
    print(f"\n--- Inspecting {name} ---")
    try:
        ds = xr.open_dataset(local_path)
        print(ds)
        print("\nVariables:")
        for v in ds.variables:
            print(f"  {v}: {ds[v].dims}")
    except Exception as e:
        print(f"Failed to read: {e}")

inspect(mag_url, "mag.nc.gz")
inspect(flux_url, "flux.nc.gz")

