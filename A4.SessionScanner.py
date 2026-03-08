import os
import zipfile
import pandas as pd

# 1. Configuration
# ----------------
Data2Folder = os.path.join("D:\\", "LTU MSc Maintenance Engineering",
    "2026.2.1 - D7015B - Industrial AI and eMaintenance - Part I Theories and Concepts",
    "Assignment4", "Data 2.zip")

# Infrasturucture Overage Area (from Data1.csv)
infra_lat_min = 60.51
infra_lat_max = 61.01
infra_lon_min = 14.52
infra_lon_max = 15.35

# 2. Scan All Sessions
# --------------------
print("Session Scanner")
print(f"Infrastructure Coverage: lat : {infra_lat_min}-{infra_lat_max}, lon {infra_lon_min}-{infra_lon_max}")
print("(Borlange-Mora Line, Bandel 331)")

results = []

with zipfile.ZipFile(Data2Folder, "r") as z:
    all_files = z.namelist()
    lat_files = [f for f in all_files if f.endswith("GPS.latitude.csv")]
    
    print(f"Found {len(lat_files)} Sessions with GPS Data.\n")
    print(f"{'SESSION':<35} {'Lat Range':<20} {'Lon Range':<20} {'Overlap?'}")
    
    for lat_file in sorted(lat_files):
        parts = lat_file.split("/")
        session_name = parts[-2] if len(parts) >= 2 else parts[0]
        
        info = z.getinfo(lat_file)
        if info.file_size < 100:
            continue
        
        try: 
            with z.open(lat_file) as f:
                df_lat = pd.read_csv(f, header=None, names=["lat"])
            df_lat = df_lat["lat"].dropna()
            df_lat = df_lat[df_lat.between(-90, 90)]
            m, s = df_lat.mean(), df_lat.std()
            df_lat = df_lat[df_lat.between(m-3*s, m+3*s)]
            lat_min = round(float(df_lat.min()), 4)
            lat_max = round(float(df_lat.max()), 4)
                
            lon_file = lat_file.replace("GPS.latitude.csv", "GPS.longitude.csv")
            if lon_file in all_files:
                with z.open(lon_file) as f:
                    df_lon = pd.read_csv(f, header=None, names=["lon"])
                df_lon = df_lon["lon"].dropna()
                df_lon = df_lon[df_lon.between(-180, 180)]
                m2, s2 = df_lon.mean(), df_lon.std()
                df_lon = df_lon[df_lon.between(m2 - 3*s2, m2 + 3*s2)]
                lon_min = round(float(df_lon.min()), 4)
                lon_max = round(float(df_lon.max()), 4)
            else:
                lon_min = lon_max = float("nan")
                
            overlap_lat = max(infra_lat_min, lat_min) < min(infra_lat_max, lat_max)
            overlap_lon = max(infra_lon_min, lon_min) < min(infra_lon_max, lon_max)
            overlaps = overlap_lat and overlap_lon
            overlap_str = "Yes - It can be Used" if overlaps else "No"
                
            print(f" {session_name:<30} {lat_min:.2f}->{lat_max:.2f} {lon_min:.2f}->{lon_max:.2f} {overlap_str}")
                
            results.append({
                "session": session_name,
                "lat_min": lat_min,
                "lat_max": lat_max,
                "lon_min": lon_min,
                "lon_max": lon_max,
                "overlaps": overlaps
            })
        except Exception as e:
            print(f" {session_name:<33} ERROR: {e}")

# 3. Summary
# ----------
df_results = pd.DataFrame(results)
good = df_results[df_results["overlaps"] == True]

print("Summary - Sessions that Overlap with Infrastructure")

if len(good) > 0:
    print(f"\n{len(good)} Session(s) found covering the Borlange-Mora are.\n")
    print("Copy one of these Session values in to A4.DashDetection.py")
    for _, row in good.iterrows():
        print(f'    SESSION = "{row["session"]}"')
        print(f'            lat {row["lat_min"]}->{row["lat_max"]}, lon {row["lon_min"]}->{row["lon_max"]}')
        print()
    print(" Pick TWO Sessions from the list above.")
    print(" to compare how the same infrastructure looks from both directions.")
else:
    print("\nNo Sessions found overlapping with infrastructure area.")
    print("Try expanding infra_lat_min/max range above.")

print("END")