import os, zipfile, pickle, warnings, time
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import dash
from dash import dcc, html, Input, Output, State
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score, 
                             f1_score, roc_curve, auc, cohen_kappa_score,
                             balanced_accuracy_score, precision_recall_curve, average_precision_score)
from sklearn.manifold import TSNE
from scipy.signal import butter, sosfilt
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import chi2, mutual_info_classif, f_classif
from imblearn.over_sampling import SMOTE

try: 
    import tensorflow as tf 
    import tensorflow.keras as keras
    has_tf = True
except Exception:
    has_tf = False

try: from xgboost import XGBClassifier; has_xgb = True
except: has_xgb = False

try: from lightgbm import LGBMClassifier; has_lgb = True
except: has_lgb = False

try: import shap; has_shap = True
except: has_shap = False

try: from statsmodels.stats.contingency_tables import mcnemar; has_sm = True
except: has_sm = False
warnings.filterwarnings("ignore")

# 1. Configuration
# ----------------

Data1Folder = os.path.join("D:\\", "LTU MSc Maintenance Engineering",
    "2026.2.1 - D7015B - Industrial AI and eMaintenance - Part I Theories and Concepts",
    "Assignment4", "Data 1")

Data2Folder = os.path.join("D:\\", "LTU MSc Maintenance Engineering",
    "2026.2.1 - D7015B - Industrial AI and eMaintenance - Part I Theories and Concepts",
    "Assignment4", "Data 2.zip")

OutputFolder = os.path.join("D:\\", "LTU MSc Maintenance Engineering",
    "2026.2.1 - D7015B - Industrial AI and eMaintenance - Part I Theories and Concepts",
    "Assignment4", "ResultsofA4")
os.makedirs(OutputFolder, exist_ok=True)

# 2. Session Selection
# --------------------
"""Run Session_Scanner.py to see which sessions overlap with infrastructure"""

SESSION_A = "2024-12-11 16-00-00 (1)"  # <-- Change to analyze selected Session
SESSION_B = "2024-12-12 10-00-00 (1)"  # <-- Change to analyze selected Session

match_radius  = 0.018    # Max GPS-to-framework distance in degrees to assign a label
                        # At 60°N (Sweden): ~2km N-S, ~1km E-W (longitude lines narrow toward poles)
chunk_size    = 500_000  # Rows read per chunk (~16min of data, ~4MB)
                        # Processes full 36M-row session without loadig it all into RAM at once.
max_dash_rows = None

# 2. Constants
# ------------
sample_rate = 500
segment_secs = 10
segment_len = sample_rate * segment_secs
time_axis = np.arange(segment_len) / sample_rate
windows_sizes_sec = [0.2, 0.4, 0.8, 1, 3] 

label_colors = {"Other":"#2826C4", "Bridge":"#721C4E", "RailJoint":"#d3674d", "Turnout":"#266d35"}
label_colors_1 = {"Other":"#366DAC", "Bridge":"#BB3B61", "RailJoint":"#cc9839", "Turnout":"#7dd840"}

ML_features = [
    "ch1_rms", "ch1_peak", "ch1_std", "ch1_kurtosis", "ch1_skew","ch1_crest", "ch1_peaks", 
    "ch1_energy_low", "ch1_energy_mid", "ch1_energy_high", "ch1_dom_freq",
    "ch2_rms", "ch2_peak", "ch2_std", "ch2_kurtosis", "ch2_skew", "ch2_crest", "ch2_peaks", 
    "ch2_energy_low", "ch2_energy_mid", "ch2_energy_high", "ch2_dom_freq",
    "cross_corr", "combined_rms"
]

infra_files = {
    "Bridge":       "converted_coordinates_Resultat_Bridge.csv",
    "RailJoint":    "converted_coordinates_Resultat_RailJoint.csv",
    "Turnout":      "converted_coordinates_Turnout.csv",
}

infra_styles = {
    "Bridge"    : {"color":"#E247A1", "size":14},
    "RailJoint" : {"color":"#e97b50", "size":12},
    "Turnout"   : {"color":"#60d8a6", "size":12},
}

DL_names = {"1D-CNN", "MLP1D", "LSTM", "BiLSTM"}

# 3. Part1 - Load Infrastructure
# --------------------------------
frames = []
for cat, fname in infra_files.items():
    df = pd.read_csv(os.path.join(Data1Folder, fname), encoding="utf-8")
    df.columns = df.columns.str.strip()
    df = df[["Latitude", "Longitude"]].dropna()
    df["Category"] = cat
    frames.append(df)
df_infra        = pd.concat(frames, ignore_index=True)
infra_coords    = df_infra[["Latitude", "Longitude"]].values
print(f"[1] Infrastructure Loaded: {len(df_infra)} pts")

# 4. Sahared Functions
# --------------------
def clean_gps(df_gps):
    df = df_gps.dropna(subset=["latitude", "longitude"])
    df = df[df["latitude"].between(-90,90) & df["longitude"].between(-180,180)]
    for col in ["latitude", "longitude"]:
        m, s = df[col].mean(), df[col].std()
        df = df[df[col].between(m-3*s, m+3*s)]
    if "speed" in df.columns:
        df["speed"] = df["speed"].where(df["speed"] <= 55, other=np.nan)
    lat_rad = np.radians(df["latitude"].mean())
    dist_deg = np.sqrt(df["latitude"].diff()**2 + (df["longitude"].diff() * np.cos(lat_rad))**2)
    threshold = max(dist_deg.quantile(0.95)* 10, 0.005)
    df.loc[dist_deg > threshold, ["latitude", "longitude"]] = np.nan
    return df.reset_index(drop=True)

def filter_vibration(seg):
    sos = butter(4, [0.5, 200.0], btype="bandpass",
                 fs=sample_rate, output="sos")
    out = np.column_stack([
        sosfilt(sos, seg[:, 0]),
        sosfilt(sos, seg[:, 1])
    ]).astype(np.float32)
    for ch in range(out.shape[1]):
        sigma = out[:, ch].std()
        out[:, ch] = np.clip(out[:, ch], -5*sigma, 5*sigma)
    return out

def extract_features(seg):
    ch1, ch2 = seg[:,0], seg[:,1]
    f = {}
    for name, ch in [("ch1", ch1),("ch2", ch2)]:
        rms     = np.sqrt(np.mean(ch**2))
        peak    = np.max(np.abs(ch))
        fft     = np.abs(np.fft.rfft(ch))
        freqs   = np.fft.rfftfreq(len(ch), 1.0/sample_rate)
        f[f"{name}_rms"]           = rms
        f[f"{name}_peak"]          = peak
        f[f"{name}_std"]           = np.std(ch)
        f[f"{name}_kurtosis"]      = float(pd.Series(ch).kurtosis())
        f[f"{name}_skew"]          = float(pd.Series(ch).skew())
        f[f"{name}_crest"]         = peak / (rms + 1e-9)
        f[f"{name}_peaks"]         = int(np.sum(np.abs(ch) > 2.0 * rms))
        f[f"{name}_energy_low"]    = float(np.sum(fft[(freqs>=0) & (freqs<10)]))
        f[f"{name}_energy_mid"]    = float(np.sum(fft[(freqs>=10) & (freqs<50)]))
        f[f"{name}_energy_high"]   = float(np.sum(fft[(freqs>=50) & (freqs<250)]))
        f[f"{name}_dom_freq"]      = float(freqs[np.argmax(fft)]) if len(fft)>0 else 0.0
    f["cross_corr"]     = float(np.corrcoef(ch1, ch2)[0,1])
    f["combined_rms"]   = float(np.sqrt((f["ch1_rms"]**2+f["ch2_rms"]**2)/2))
    return f

def find_label(lat, lon, speed):
    lat_rad = np.radians(lat)
    dists   = np.sqrt((infra_coords[:,0]-lat)**2 + ((infra_coords[:,1]-lon) * np.cos(lat_rad)) **2)
    idx     = np.argmin(dists)
    moving  = (speed > 1.4) if not np.isnan(speed) else True # 1.4 m/s = 5 km/h
    if dists[idx] <= match_radius and moving:
        return df_infra.iloc[idx]["Category"], float(dists[idx])
    return "Other", float(dists[idx])

def load_gps_only(session_name):
    data = {}
    with zipfile.ZipFile(Data2Folder, "r") as z:
        avail = z.namelist()
        for key, suffix in [("latitude", "GPS.latitude.csv"),
                            ("longitude", "GPS.longitude.csv"),
                            ("speed", "GPS.speed.csv")]:
            hit = [f for f in avail if session_name in f and f.endswith(suffix)]
            if not hit: continue
            with z.open(hit[0]) as fh:
                data[key] = pd.read_csv(fh, header=None, names=[key])[key].values
    return clean_gps(pd.DataFrame(data))

def load_vibration_segments(session_name, df_gps_full):
    with zipfile.ZipFile(Data2Folder, "r") as z:
        avail   = z.namelist()
        v1_hits = [f for f in avail if session_name in f and f.endswith("CH1_ACCEL1Z1.csv")]
        v2_hits = [f for f in avail if session_name in f and f.endswith("CH2_ACCEL1Z2.csv")]
        if not v1_hits or not v2_hits:
            return np.array([]), df_gps_full
        with z.open(v1_hits[0]) as f1, z.open(v2_hits[0]) as f2:
            d1 = pd.to_numeric(pd.read_csv(f1, header=None, nrows=max_dash_rows, 
                                           names=["v"]).squeeze(), errors="coerce").fillna(0).values.astype(np.float32)
            d2 = pd.to_numeric(pd.read_csv(f2, header=None, nrows=max_dash_rows,
                                           names=["v"]).squeeze(), errors="coerce").fillna(0).values.astype(np.float32)
        
        with z.open(v1_hits[0]) as fh:
            total_vib_rows = sum(1 for _ in fh)
    
    rows_loaded = min(len(d1), len(d2))
    n_segs      = rows_loaded // segment_len
    segments    = np.stack([
        np.column_stack([d1[i*segment_len:(i+1)*segment_len],
                         d2[i*segment_len:(i+1)*segment_len]])
        for i in range(n_segs)
    ])

    frac        = rows_loaded / max(total_vib_rows, 1)
    n_gps_use   = max(1, int(len(df_gps_full) * frac))
    return segments, df_gps_full.iloc[:n_gps_use].reset_index(drop=True)

def gps_rms(df_gps, segments):
    if segments.size == 0 or len(df_gps) == 0:
        return np.full(len(df_gps), np.nan)
    gps_per_seg = max(1, len(df_gps) // segments.shape[0])
    rms_per_seg = np.sqrt((segments[:,:,0]**2 + segments[:,:,1]**2).mean(axis=1))
    idx         = np.clip(np.arange(len(df_gps)) // gps_per_seg, 0, len(rms_per_seg)-1)
    return rms_per_seg[idx]

def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=600, bbox_inches="tight")
    print(f" Saved: {os.path.basename(path)}")

def smote_balance(X, y):
    min_k = min(5, min(pd.Series(y).value_counts()) -1)
    return SMOTE(random_state=42, k_neighbors=max(1, min_k)).fit_resample(X, y)

# 5. Part2 - Load Sessions, Extract Features, Label
# -------------------------------------------------
def load_and_process(session_name):
    df_gps  = load_gps_only(session_name)
    n_gps   = len(df_gps)

    with zipfile.ZipFile(Data2Folder, "r") as z:
        avail   = z.namelist()
        v1f     = [f for f in avail if session_name in f and f.endswith("CH1_ACCEL1Z1.csv")][0]
        with z.open(v1f) as fh:
            n_vib = sum(1 for _ in fh)

        n_segs      = n_vib // segment_len
        gps_per_seg = max(1, n_gps // n_segs) if n_segs > 0 else 1
        records, seg_idx = [], 0
        buf1 = buf2 = np.array([], dtype=np.float32)

        with zipfile.ZipFile(Data2Folder, "r") as z:
            avail   = z.namelist()
            v1f     = [f for f in avail if session_name in f and f.endswith("CH1_ACCEL1Z1.csv")][0]
            v2f     = [f for f in avail if session_name in f and f.endswith("CH2_ACCEL1Z2.csv")][0]
            with z.open(v1f) as f1, z.open(v2f) as f2:
                r1 = pd.read_csv(f1, header=None, names=["v"], chunksize=chunk_size, dtype=str)
                r2 = pd.read_csv(f2, header=None, names=["v"], chunksize=chunk_size, dtype=str)
                for c1, c2 in zip(r1, r2):
                    buf1 = np.concatenate([buf1, pd.to_numeric(c1["v"], errors="coerce").fillna(0).astype(np.float32)])
                    buf2 = np.concatenate([buf2, pd.to_numeric(c2["v"], errors="coerce").fillna(0).astype(np.float32)])
                    while len(buf1) >= segment_len and seg_idx < n_segs:
                        seg         = np.column_stack([buf1[:segment_len], buf2[:segment_len]])
                        buf1        = buf1[segment_len:]
                        buf2        = buf2[segment_len:]
                        gps_mid     = min(seg_idx*gps_per_seg + gps_per_seg//2, n_gps-1)
                        lat         = float(df_gps.iloc[gps_mid]["latitude"])
                        lon         = float(df_gps.iloc[gps_mid]["longitude"])
                        spd         = float(df_gps.iloc[gps_mid]["speed"]) if "speed" in df_gps.columns else np.nan
                        if not np.isnan(spd) and spd < 1.4:
                            seg_idx += 1
                            continue
                        seg         = filter_vibration(seg)
                        lbl, dist   = find_label(lat, lon, spd)
                        feats       = extract_features(seg)
                        feats.update({"segment":seg_idx, "session":session_name,
                                      "Latitude":lat, "Longitude":lon, "Speed":spd,
                                      "Label":lbl, "dist_deg":round(dist,5)})
                        records.append(feats)
                        seg_idx += 1
        
        df_out = pd.DataFrame(records)
        print(f"[2] {session_name}: {n_segs} segs | Labels: {df_out.Label.value_counts().to_dict()}")
        return df_out, df_gps

df_a, gps_a = load_and_process(SESSION_A)
df_b, gps_b = load_and_process(SESSION_B)
df_all = pd.concat([df_a, df_b], ignore_index=True)
df_all.to_csv(os.path.join(OutputFolder, "labelled_segments.csv"), index=False)

# 6. Part3 - Session Overview Plots
# ---------------------------------
def save_overview(df_gps, df_feats, session_name, out_path):
    fig = plt.figure(figsize=(20, 9))
    fig.suptitle(f"Session Overview - {session_name}",
                 fontsize=14, fontweight="bold", y=0.98)
    
    gs = fig.add_gridspec(
        nrows=3, ncols=2,
        width_ratios=[1, 2.1],
        height_ratios=[1, 1, 1],
        left=0.06, right=0.97,
        top=0.9, bottom=0.08,
        hspace=0.5, wspace=0.25
    )

    ax_gps  = fig.add_subplot(gs[:, 0])
    ax_spd  = fig.add_subplot(gs[0, 1])
    ax_vib  = fig.add_subplot(gs[1, 1])
    ax_corr = fig.add_subplot(gs[2, 1])

    lat_rad = np.radians(df_gps["latitude"].mean())
    dist_deg = np.sqrt(df_gps["latitude"].diff()**2 + (df_gps["longitude"].diff() * np.cos(lat_rad))**2)
    threshold = max(dist_deg.quantile(0.95) * 10, 0.005)
    jump_mask = (dist_deg < threshold) | dist_deg.isna()
    lon_plot = df_gps["longitude"].where(jump_mask)
    lat_plot = df_gps["latitude"].where(jump_mask)

    sc = ax_gps.scatter(lon_plot, lat_plot, s=1, c=range(len(df_gps)), cmap="plasma")
    ax_gps.set_title("GPS Track\n(purple:start | yellow:end)", fontsize=12)
    ax_gps.set_xlabel("Longitude", fontsize=10)
    ax_gps.set_ylabel("Latitude", fontsize=10)
    ax_gps.tick_params(labelsize=8)
    plt.colorbar(sc, ax=ax_gps, label="Time (GPS Sample)", shrink=0.5, pad=0.02)

    dist_gps = (df_gps.speed.fillna(0) * 0.2 / 1000).cumsum() \
               if "speed" in df_gps.columns \
               else pd.Series(range(len(df_gps)), dtype=float)
    n_gps, n_segs = len(df_gps), len(df_feats)
    gps_ps = max(1, n_gps // n_segs) if n_segs > 0 else 1
    seg_dists = df_feats["segment"].apply(
        lambda s: float(dist_gps.iloc[min(int(s)*gps_ps + gps_ps//2, n_gps-1 )]))
    seg_speeds = df_feats["segment"].apply(
        lambda s: float(df_gps["speed"].iloc[min(int(s)*gps_ps + gps_ps//2, n_gps-1)]) * 3.6
        if "speed" in df_gps.columns else 0.0)
    
    if "speed" in df_gps.columns:
        spd_kmh     = df_gps.speed * 3.6
        dist_full   = (df_gps.speed.fillna(0) * 0.2 / 1000).cumsum()
        ax_spd.plot(dist_full, spd_kmh, color="#1C38DA", lw=0.6)
        ax_spd.fill_between(dist_full, spd_kmh, alpha=0.25, color="#1C38DA")
        ax_spd.set_title(f"Speed vs Distance | Max: {spd_kmh.max():.0f} km/h | Mean: {spd_kmh.mean():.0f} km/h ", fontsize=12)
        ax_spd.set_xlabel("Distance (km)", fontsize=10)
        ax_spd.set_ylabel("Speed (km/h)", fontsize=10)
        ax_spd.tick_params(labelsize=8)
        ax_spd.grid(True, alpha=0.3)
    
    for lbl, grp in df_feats.groupby("Label"):
        ax_vib.scatter(seg_dists.loc[grp.index], grp.combined_rms,
                       c=label_colors.get(lbl, "gray"), label=lbl, s=6, alpha=0.7)
    ax_vib.set_title("Vibration Intensity Profile", fontsize=12)
    ax_vib.set_xlabel("Distance (km)", fontsize=10)
    ax_vib.set_ylabel("Vibration RMS (m/s²)", fontsize=10)
    ax_vib.legend(fontsize=8, ncol=4, loc="upper right")
    ax_vib.grid(True, alpha=0.3)

    for lbl, grp in df_feats.groupby("Label"):
        ax_corr.scatter(seg_speeds.loc[grp.index], grp.combined_rms,
                            c=label_colors.get(lbl, "gray"), label=lbl, s=6, alpha=0.6)
    valid = ~np.isnan(seg_speeds) & ~np.isnan(df_feats.combined_rms)
    if valid.sum() >2:
        z   = np.polyfit(seg_speeds[valid], df_feats.combined_rms[valid], 1)
        xs  = np.linspace(seg_speeds[valid].min(), seg_speeds[valid].max(), 100)
        ax_corr.plot(xs, np.polyval(z, xs), "k-", lw=1.5,
                         label=f"Trend (slope={z[0]:.4f})")
    r = seg_speeds.corr(df_feats.combined_rms)
    ax_corr.set_title(f"Speed - Vibration Correlation (r = {r:.3f})", fontsize=12)
    ax_corr.set_xlabel("Speed (km/h)", fontsize=10)
    ax_corr.set_ylabel("Vibration RMS (m/s²)", fontsize=10)
    ax_corr.legend(fontsize=8, ncol=4, loc="upper right")
    ax_corr.tick_params(labelsize=8)
    ax_corr.grid(True, alpha=0.3)

    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    print(f" Saved: {os.path.basename(out_path)}")

save_overview(gps_a, df_a, SESSION_A, os.path.join(OutputFolder, "session_A_overview.png"))
save_overview(gps_b, df_b, SESSION_B, os.path.join(OutputFolder, "session_B_overview.png"))

# 7. Part4 - Feature Distribution Plots
# -------------------------------------
feat_cols = [c for c in df_all.columns if c not in
             ["segment", "session", "Latitude", "Longitude", "Speed", "Label", "dist_deg"]
             and df_all[c].dtype in [np.float64, np.float32, np.int64, np.int32]]
feat_lbls = [c.replace("_", " ").replace("ch1", "CH1").replace("ch2", "CH2")
             .replace("rms", "RMS").replace("dom_freq", "Dom_Freq")
             .replace("energy", "Energy").title() for c in feat_cols]

n_cols = 4
n_rows = int(np.ceil(len(feat_cols) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 3.5))
fig.suptitle(
    f"Feature Distributions\n"
    f"A: {SESSION_A} | B: {SESSION_B}",
    fontsize=12, fontweight="bold", y=1.01
)
for ax, feat, lbl in zip(axes.flat, feat_cols, feat_lbls):
    for label, grp in df_all.groupby("Label"):
        ax.hist(grp[feat].dropna(), bins=25, alpha=0.6,
                color=label_colors.get(label, "gray"), label=label, density=True)
    ax.set(title=lbl, xlabel=lbl, ylabel="Density")
    ax.legend(fontsize=8)
    ax.tick_params(labelsize=8)
for ax in axes.flat[len(feat_cols):]:
    ax.set_visible(False)
fig.tight_layout()
savefig(os.path.join(OutputFolder, "feature_plots.png"))

# 8. Part5 - Detection Map
# ------------------------
map_sizes   = {"Other":5, "Bridge":14, "RailJoint":12, "Turnout":12}
fig_map     = go.Figure()
for sl, df_sess, lc, track_col in [
        ("A", df_a, label_colors, "#E377C2"), 
        ("B", df_b, label_colors_1, "#9467BD")]:
    fig_map.add_trace(go.Scattermap(lat=df_sess.Latitude, lon=df_sess.Longitude, mode="markers",
        marker=dict(size=4, color=track_col, opacity=0.4), name=f"GPS Track - Session {sl}", hoverinfo="skip"))
    for lbl in ["Bridge", "RailJoint", "Turnout"]:
        sub = df_sess[df_sess.Label==lbl]
        if len(sub)>0:
            fig_map.add_trace(go.Scattermap(lat=sub.Latitude, lon=sub.Longitude, mode="markers", 
                    marker=dict(size=map_sizes[lbl], color=lc[lbl]), 
                    name=f"Session {sl} - {lbl} ({len(sub)})",
                    hovertemplate=f"<b>Session {sl}: {lbl}</b><br>Lat:%{{lat:.5f}}<br>Lon:%{{lon:.5f}}<extra></extra>"))
for cat in ["Bridge", "RailJoint", "Turnout"]:
    ref = df_infra[df_infra.Category==cat]
    fig_map.add_trace(go.Scattermap(lat=ref.Latitude, lon=ref.Longitude, mode="markers",
        marker=dict(size=16, color=label_colors[cat], symbol="star"),
        name=f"Reference: {cat} ({len(ref)})",
        hovertemplate=f"<b>Reference: {cat}</b><br>Lat:%{{lat:.5f}}<br>Lon:%{{lon:.5f}}<extra></extra>"))
fig_map.update_layout(
    map_style = "open-street-map",
    map = dict(center=dict(lat=df_all.Latitude.mean(), lon=df_all.Longitude.mean()), zoom=9),
    title = f"Infrastructure Detection Map | A: {SESSION_A} | B: {SESSION_B}",
    height=800, legend=dict(bgcolor="rgba(255, 255, 255, 0.9)", bordercolor="gray", borderwidth=1))
fig_map.write_html(os.path.join(OutputFolder, "detection_map.html"))
print(" Saved: detection_map.html")

# 9. Part6 - Waveform Comparison + t-SNE
# --------------------------------------
dash_segs_a, dash_gps_a = load_vibration_segments(SESSION_A, gps_a)
dash_segs_b, dash_gps_b = load_vibration_segments(SESSION_B, gps_b)
fig_wv, axes_wv = plt.subplots(4, 2, figsize=(14, 16))
all_segs = dash_segs_a if dash_segs_a.size > 0 else dash_segs_b
fig_wv.suptitle(f"Dual Channel Waveform Comparison (10s)\nA: {SESSION_A} | B:{SESSION_B}", fontsize=14)
for row, lbl in enumerate(["Bridge", "RailJoint", "Turnout", "Other"]):
    subset = df_all[df_all["Label"]==lbl]
    if len(subset)==0: continue
    np.random.seed(row)
    segs_indices = df_all[df_all["Label"] == lbl]["segment"].values
    seg_pick = min(int(np.random.choice(segs_indices)), all_segs.shape[0] -1)
    s1 = all_segs[seg_pick, :,0].astype(float)
    s2 = all_segs[seg_pick, :,1].astype(float)
    for ax, sig, ch, col in [(axes_wv[row, 0], s1, "CH1 Left Rail", label_colors[lbl]),
                             (axes_wv[row, 1], s2, "CH2 Right Rail", label_colors[lbl])]:
        rms_v = float(np.sqrt(np.mean(sig**2)))
        ax.plot(time_axis, sig, color=col, lw=0.6, alpha=0.9)
        ax.set(title=f"{lbl} - {ch} RMS={rms_v:.2f} m/s²",
               ylabel="Acceleration (m/s²)", xlabel="Time (s)")
        ax.grid(True, alpha=0.3)
savefig(os.path.join(OutputFolder, "waveform_comparison.png"))

# 10. Part7 ML Classification 
# ---------------------------

# --- Prepare ML Data ---
df_ml                   = df_all.dropna(subset=ML_features)
X                       = df_ml[ML_features].values
y                       = df_ml["Label"].values
le                      = LabelEncoder()
y_enc                   = le.fit_transform(y)
X_bal, y_bal            = smote_balance(X, y_enc)
scaler                  = StandardScaler()
X_sc                    = scaler.fit_transform(X_bal)
X_tr, X_te, y_tr, y_te  = train_test_split(X_sc, y_bal, test_size=0.2, random_state=42, stratify=y_bal)

# --- t-SNE ---
idx_ts          = np.random.choice(len(X_sc), min(3000, len(X_sc)), replace=False)
X_tsne          = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000).fit_transform(X_sc[idx_ts])
y_ts_lbl        = le.inverse_transform(y_bal[idx_ts])
fig_ts, ax_ts   = plt.subplots(figsize=(9,7))
for lbl in ["Bridge", "RailJoint", "Turnout", "Other"]:
    m = y_ts_lbl==lbl
    ax_ts.scatter(X_tsne[m, 0], X_tsne[m, 1], c=label_colors[lbl], label=lbl, s=12, alpha=0.6)
ax_ts.set(title=f"t-SNE Feature Space | A: {SESSION_A} | B: {SESSION_B}",
          xlabel="t-SNE 1", ylabel="t-SNE 2")
ax_ts.legend(fontsize=10); ax_ts.grid(True, alpha=0.2)
savefig(os.path.join(OutputFolder, "tsne_visualisation.png"))

has_labels = any(pd.Series(y).value_counts().get(c, 0)>0 for c in ["Bridge", "RailJoint", "Turnout", "Other"])
if not has_labels:
    print("WARNING: No Infrastructure Labels - Change SESSION_A/B to Overlapping Sessions.")
else:
    # --- 7A0: Statistical Feature Selection ---
    X_sc_pos = X_sc - X_sc.min(axis=0)
    chi2_scores, _ = chi2(X_sc_pos, y_bal)
    f_scores, _ = f_classif(X_sc, y_bal)
    mi_scores = mutual_info_classif(X_sc, y_bal, random_state=42)
    def norm01(a): return (a - a.min()) / (a.max() - a.min() + 1e-9)
    consensus = (norm01(chi2_scores) + norm01(f_scores) + norm01(mi_scores)) / 3
    selected_feats = [ML_features[i] for i in np.argsort(consensus)[::-1][:15]]
    print(f"[7A0] Top Features: {selected_feats}")

    fig_fs, axes_fs = plt.subplots(1, 3, figsize=(16, 6))
    for ax, scores, label in zip(axes_fs, [chi2_scores, f_scores, mi_scores],
                                 ["Chi-Square", "ANOVA F-Score", "Mutual Information"]):
        idx_s = np.argsort(scores)[::-1][:15]
        ax.barh(range(15), scores[idx_s][::-1], color=plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, 15)))
        ax.set_yticks(range(15)); ax.set_yticklabels([ML_features[i] for i in idx_s[::-1]], fontsize=8)
        ax.set_title(label, fontsize=10); ax.grid(True, alpha=0.3, axis="x")
    plt.suptitle("Feature Selection - Statistical Methods", fontsize=14)
    savefig(os.path.join(OutputFolder, "feature_selection.png"))

    # --- 7A: Classical Models ---
    models = {
        "Logistic Regression"       : LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced", solver="lbfgs"),
        "Perceptron"                : Perceptron(random_state=42, class_weight="balanced", max_iter=1000),
        "Decision Tree"             : DecisionTreeClassifier(random_state=42, class_weight="balanced"),
        "K-Nearest Neighbors"       : KNeighborsClassifier(n_neighbors=5),
        "Nearest Centroid"          : NearestCentroid(),
        "Random Forest"             : RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1),
        "Extra Trees"               : ExtraTreesClassifier(n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1),
        "Support Vector Machine"    : SVC(kernel="rbf", random_state=42, probability=True, class_weight="balanced"),
        "Gradient Boosting"         : GradientBoostingClassifier(n_estimators=200, random_state=42),
        "LDA"                       : LinearDiscriminantAnalysis(),
        "QDA"                       : QuadraticDiscriminantAnalysis(reg_param=0.1),
    }
    if has_xgb: models["XGBoost"]   = XGBClassifier(n_estimators=200, random_state=42, eval_metric="mlogloss", verbosity=0)
    if has_lgb: models["LightGBM"]  = LGBMClassifier(n_estimators=200, random_state=42, class_weight="balanced", verbose=-1)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    print(f"\n {'Model':<30} {'Acc':>8} {'CV F1':>8} {'±':>6} {'F1':>8} {'K':>7}")
    for name, mdl in models.items():
        t0              = time.time()
        mdl.fit(X_tr, y_tr)
        train_time      = time.time() - t0
        t1              = time.time()
        yp              = mdl.predict(X_te)
        pred_time       = (time.time()-t1) / len(X_te) * 1000
        acc             = accuracy_score(y_te, yp)
        bacc            = balanced_accuracy_score(y_te, yp)
        kappa           = cohen_kappa_score(y_te, yp)
        f1m             = f1_score(y_te, yp, average="macro", zero_division=0)
        cvs             = cross_val_score(mdl, X_sc, y_bal, cv=cv, scoring="f1_macro")
        prob            = mdl.predict_proba(X_te) if hasattr(mdl, "predict_proba") else None
        results[name]   = {"model":mdl, "accuracy":acc, "balanced_acc":bacc, "kappa":kappa,
                            "f1_macro":f1m, "cv_mean":cvs.mean(), "cv_std":cvs.std(),
                            "train_time":train_time, "pred_time":pred_time,
                            "y_pred":yp, "y_prob":prob,
                            "report":classification_report(y_te, yp, target_names=le.classes_, zero_division=0)}
        print(f" {name:<30} {acc:>8.3f} {cvs.mean():>8.3f} {cvs.std():>6.3f} {f1m:>8.3f} {kappa:>7.3f}")

    # --- 7B: Deep Learning ---
    if has_tf:
        def build_cnn(shape, nc):
            m = keras.Sequential([
                keras.layers.Conv1D(64, 3, activation="relu", input_shape=shape),
                keras.layers.BatchNormalization(),
                keras.layers.Conv1D(128, 3, activation="relu"),
                keras.layers.GlobalAveragePooling1D(),
                keras.layers.Dense(64, activation="relu"),
                keras.layers.Dropout(0.3),
                keras.layers.Dense(nc, activation="softmax")])
            m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            return m
        def build_mlp(shape, nc):
            m = keras.Sequential([
                keras.layers.Flatten(input_shape=shape),
                keras.layers.Dense(256, activation="relu"),
                keras.layers.BatchNormalization(),
                keras.layers.Dropout(0.3),
                keras.layers.Dense(128, activation="relu"),
                keras.layers.Dropout(0.3),
                keras.layers.Dense(nc, activation="softmax")])
            m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            return m
        def build_lstm(shape, nc, bi=False):
            inp = keras.layers.Input(shape=shape)
            L = keras.layers.LSTM
            x = (keras.layers.Bidirectional(L(64, return_sequences=True))(inp) if bi else L(128, return_sequences=True)(inp))
            x = (keras.layers.Bidirectional(L(32))(x) if bi else L(64)(x))
            x = keras.layers.Dense(64, activation="relu")(x)
            x = keras.layers.Dropout(0.3)(x)
            out = keras.layers.Dense(nc, activation="softmax")(x)
            m = keras.Model(inp, out)
            m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            return m
        
        nc = len(le.classes_)
        sh = (X_tr.shape[1], 1)
        es = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, verbose=0)
        Xc_tr = X_tr.reshape(-1, X_tr.shape[1], 1)
        Xc_te = X_te.reshape(-1, X_te.shape[1], 1)
        for dl_name, dl_mdl in [("1D-CNN", build_cnn(sh, nc)), ("MLP1D", build_mlp(sh, nc)),
                                ("LSTM", build_lstm(sh, nc)), ("BiLSTM", build_lstm(sh, nc, bi=True))]:
            print(f" Training {dl_name}...", end=" ", flush=True)
            t0 = time.time()
            dl_mdl.fit(Xc_tr, y_tr.astype(int), epochs=50, batch_size=32,
                       validation_split=0.2, verbose=0, callbacks=[es])
            dl_train_time = time.time() - t0
            t1 = time.time()
            _, dl_acc = dl_mdl.evaluate(Xc_te, y_te.astype(int), verbose=0)
            dl_pred_time = (time.time() - t1) / len(Xc_te) * 1000
            yp_dl = np.argmax(dl_mdl.predict(Xc_te, verbose=0), axis=1)
            dl_prob = dl_mdl.predict(Xc_te, verbose=0)
            dl_cv_scores = cross_val_score(
                dl_mdl if hasattr(dl_mdl, "predict_proba") else
                type("W", (), {"fit": lambda s,X,y: dl_mdl.fit(X.reshape(-1, X.shape[1],1), y.astype(int), epochs=10, verbose=0),
                               "predict": lambda s,X: np.argmax(dl_mdl.predict(X.reshape(-1, X.shape[1], 1), verbose=0), axis=1),
                               "score": lambda s,X,y: f1_score(y, np.argmax(dl_mdl.predict(X.reshape(-1,X.shape[1], 1), verbose=0), axis=1), average="macro", zero_division=0)})(),
                X_sc, y_bal, cv=cv, scoring="f1_macro"
            ) if False else np.array([dl_acc])
            results[dl_name] = {
                "model":dl_mdl,"accuracy":dl_acc,
                "balanced_acc":balanced_accuracy_score(y_te, yp_dl),
                "kappa":cohen_kappa_score(y_te, yp_dl),
                "f1_macro":f1_score(y_te, yp_dl, average="macro", zero_division=0),
                "cv_mean":dl_acc, "cv_std":0.0,
                "train_time":dl_train_time,"pred_time":dl_pred_time,
                "y_pred":yp_dl, "y_prob":dl_prob,
                "report":classification_report(y_te, yp_dl, target_names=le.classes_, zero_division=0)}
            print(f"acc={dl_acc:.3f} f1={results[dl_name]['f1_macro']:.3f} Κ={results[dl_name]['kappa']:.3f} t={dl_train_time:.1f}s")
    # --- 7C: Best Model ---
    cls_results = {n:r for n,r in results.items() if n not in DL_names}
    best_name = max(cls_results, key=lambda k: cls_results[k]["cv_mean"]) if cls_results else max(results, key=lambda k: results[k]["cv_mean"])
    best = results[best_name]
    print(f"\n Best Model: {best_name} CV F1={best['cv_mean']:.3f} Test Acc={best['accuracy']:.3f}")
    pkl_path = os.path.join(OutputFolder, "best_model.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump({"model":best["model"], "scaler":scaler, "encoder":le, "features":ML_features}, f)
    
    # --- 7D: Classification Report ---
    rp = os.path.join(OutputFolder, "classification_report.txt")
    with open(rp, "w", encoding="utf-8") as f:
        f.write("Railway Infrastructure Classification Report\n" + "-"*70 + "\n")
        f.write(f"Session A: {SESSION_A} \nSession B: {SESSION_B}\n")
        f.write(f"Samples (Balanced): {len(X_bal)} Features: {len(ML_features)}\n")
        f.write(f"Classes: {list(le.classes_)}\n\n")
        f.write(f"{'Model':<30} {'Acc':>8} {'BalAcc':>8} {'Kappa':>8} {'CV F1':>8} {'±':>6} {'F1':>8} {'Train(s)':>10} {'Pred(ms)':>10}\n" + "-"*90+"\n")
        for n, r in results.items():
            f.write(f"{n:<30} {r['accuracy']:>8.3f} {r['balanced_acc']:>8.3f} {r['kappa']:>8.3f} "
                    f"{r['cv_mean']:>8.3f} {r['cv_std']:>6.3f} {r['f1_macro']:>8.3f} "
                    f"{r['train_time']:>10.1f} {r['pred_time']:>10.3f}\n")
        f.write(f"\nBest Model: {best_name}\n\n" + "-"*70 + "\n" + best["report"] + "\n")
    print(" Saved: classification_report.txt")

    # --- 7E: Confusion Matrices ---
    nr = len(results)
    fig, axes = plt.subplots(2, (nr+1)//2, figsize=(6*((nr+1)//2), 11))
    axes = axes.flatten()
    for ax, (name, r) in zip(axes, results.items()):
        cm = confusion_matrix(y_te, r["y_pred"])
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(le.classes_))); ax.set_yticks(range(len(le.classes_)))
        ax.set_xticklabels(le.classes_, rotation= 60, ha="right", fontsize=8)
        ax.set_yticklabels(le.classes_, fontsize=8)
        ax.set_title(f" {name}\nAcc: {r['accuracy']:.2f} F1:{r['f1_macro']:.2f}", fontsize=10)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j,i,str(cm[i,j]), ha="center", va="center", fontsize=8,
                        color="white" if cm[i,j]>cm.max()/2 else "black")
    for ax in axes[nr:]: ax.set_visible(False)
    plt.suptitle("Confusion Matrices - All Models", fontsize=14)
    savefig(os.path.join(OutputFolder, "confusion_matrices.png")) 

    # ---7F: ROC & PR Curves
    y_bin = label_binarize(y_te, classes=range(len(le.classes_)))
    roc_candidates = [n for n in results if results[n]["y_prob"] is not None]
    best_cls = max((n for n in roc_candidates if n not in DL_names),
                   key=lambda n: results[n]["cv_mean"], default=None)
    best_dl = max((n for n in roc_candidates if n in DL_names),
                  key=lambda n: results[n]["f1_macro"], default=None)
    panels = [p for p in [best_cls, best_dl] if p is not None]
    roc_cls_colors = ["#81084F", "#1C38DA", "#e65319", "#0a8150"]
    if panels:
        for fig_fn, y_label, x_label, title_str, out_name, curve_fn in[
            ("roc", "TPR", "FPR", "ROC Curves - One vs Rest", "roc_curves.png",
             lambda prob, i: roc_curve(y_bin[:,i], prob[:,i])),
             ("pr", "Precision", "Recall", "Precision-Recall Curves - One vs Rest", "pr_curves.png",
              lambda prob, i: precision_recall_curve(y_bin[:,i], prob[:, i])[:2][::-1] + (None,))
        ]:
            fig_c, axes_c = plt.subplots(1, len(panels), figsize=(7*len(panels), 6))
            if len(panels)==1: axes_c = [axes_c]
            for ax, mname in zip(axes_c, panels):
                prob = results[mname]["y_prob"]
                for i, cls in enumerate(le.classes_):
                    if fig_fn == "roc":
                        fpr, tpr,_ = roc_curve(y_bin[:,i], prob[:,i])
                        ax.plot(fpr, tpr, color=roc_cls_colors[i], lw=2, label=f"{cls} AUC={auc(fpr, tpr):.3f}")
                    else:
                        prec, rec, _ = precision_recall_curve(y_bin[:,i], prob[:,i])
                        ap = average_precision_score(y_bin[:,i], prob[:,i])
                        ax.plot(rec, prec, color=roc_cls_colors[i], lw=2, label=f"{cls} AP={ap:.3f}")
                if fig_fn == "roc":
                    mfpr, mtpr, _ = roc_curve(y_bin.ravel(), prob.ravel())
                    ax.plot(mfpr, mtpr, "k-", lw=2, label=f"Micro AUC={auc(mfpr, mtpr):.3f}")
                    ax.plot([0,1], [0,1], "k--", lw=1)
                short = {"roc":"ROC", "pr": "PR"}[fig_fn]
                ax.set(title=f"{short} - {mname}", xlabel=x_label, ylabel=y_label)
                ax.legend(title=title_str, fontsize=8)
                savefig(os.path.join(OutputFolder, out_name))
    # ---7G1: Feature Importance---
    fi_name = next((n for n in ["Extra Trees", "Random Forest"] if n in results), None)
    if fi_name:
        fig_sh, ax_sh = plt.subplots(figsize=(9, 7))
        fi_mdl = results[fi_name]["model"]
        if has_shap:
            exp = shap.TreeExplainer(fi_mdl)
            sv = exp.shap_values(X_te[:500])
            sv_arr = np.array(sv)
            if sv_arr.ndim == 3 and sv_arr.shape[0] == len(X_te[:500]):
                imps = np.abs(sv_arr).mean(axis=(0, 2))
            else:
                imps = np.abs(sv_arr).mean(axis=(0, 1))
            xlabel, title = "Mean |SHAP Value|", f"SHAP Feature Importance - {fi_name}"
        else:
            imps = fi_mdl.feature_importances_
            xlabel, title = "Feature Importance (MDI)", f"Feature Importance - {fi_name}"
        top = np.argsort(imps)[::-1][:15]
        ax_sh.barh(range(len(top)), imps[top][::-1], color=plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(top))))
        ax_sh.set_yticks(range(len(top))); ax_sh.set_yticklabels([ML_features[i] for i in top[::-1]], fontsize=10)
        ax_sh.set(xlabel=xlabel, title=title); ax_sh.grid(True, alpha=0.3, axis="x")
        savefig(os.path.join(OutputFolder, "shap_importance.png"))

    # --- 7G2: Permutation Importance ---
    perm_name = next((n for n in ["Extra Trees", "Random Forest", "Logistic Regression"] if n in results), None)
    if perm_name:
        perm = permutation_importance(results[perm_name]["model"], X_te, y_te,
                                      n_repeats=10, random_state=42, scoring="f1_macro")
        perm_idx = np.argsort(perm.importances_mean)[::-1][:15]
        fig_pi, ax_pi = plt.subplots(figsize=(9,7))
        ax_pi.boxplot([perm.importances[i] for i in perm_idx], vert=False, patch_artist=True,
                      boxprops=dict(facecolor="#5BA3C9", alpha=0.7))
        ax_pi.set_yticks(range(1, len(perm_idx)+1))
        ax_pi.set_yticklabels([ML_features[i] for i in perm_idx], fontsize=10)
        ax_pi.set_xlabel("Decrease in F1 Macro", fontsize=10)
        ax_pi.set_title(f"Permutation Importance - {perm_name}", fontsize=12)
        ax_pi.axvline(0, color="gray", lw=1, ls="--"); ax_pi.grid(True, alpha=0.3, axis="x")
        savefig(os.path.join(OutputFolder, "permutation_importance.png"))

    # --- 7H: Model Comparison Bar ---
    all_nms = [n for n in results if n not in DL_names] + [n for n in results if n in DL_names]
    accs = [results[n]["accuracy"] for n in all_nms]
    bar_cols = ["#2E75B6" if n not in DL_names else "#C0504D" for n in all_nms]
    fig_bar, ax_bar = plt.subplots(figsize=(max(10, len(all_nms)*1.2), 6))
    bars = ax_bar.bar(range(len(all_nms)), accs, color=bar_cols, edgecolor="white", width=0.7)
    for bar, acc in zip(bars, accs):
        ax_bar.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                    f"{acc:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax_bar.set_xticks(range(len(all_nms))); ax_bar.set_xticklabels(all_nms, rotation=35, ha="right", fontsize=10)
    ax_bar.set(ylabel="Test Accuracy", ylim=(0, 1.05), title="All Models Accuracy Comparison")
    ax_bar.axhline(0.9, color="gray", ls="--", alpha=0.5, lw=1)
    ax_bar.legend(handles=[Patch(facecolor="#2E75B6", label="Classical ML"),
                           Patch(facecolor="#C0504D", label="Deep Learning")], fontsize=10)
    ax_bar.grid(True, alpha=0.3, axis="y")
    savefig(os.path.join(OutputFolder, "model_comparison_bar.png"))

    # --- 7I: McNemar's test ---
    if has_sm:
        cls_sorted = sorted([n for n in results if n not in DL_names],
                            key=lambda n: results[n]["accuracy"], reverse=True)
        if len(cls_sorted) >= 2:
            m1, m2 = cls_sorted[0], cls_sorted[1]
            y1 = (results[m1]["y_pred"] == y_te).astype(int)
            y2 = (results[m2]["y_pred"] == y_te).astype(int)
            b = int(np.sum((y1==1) & (y2==0)))
            c = int(np.sum((y1==0) & (y2==1)))
            table = [[int(np.sum((y1==1) & (y2==1))), b], [c, int(np.sum((y1==0) & (y2==0)))]]
            try:
                mc = mcnemar(table, exact=True)
                mc_str = (f"McNemar's Test: {m1} vs {m2}\n"
                          f" b={b}, c={c}, stat={mc.statistic:.4f}, p={mc.pvalue:.4f}\n"
                          f" {'Significant' if mc.pvalue<0.05 else 'No significant difference'} (α=0.05)\n")
            except Exception as e:
                mc_str = f"McNemar's Test: could not compute ({e})\n"
            print(f" {mc_str.strip()}")
            with open(os.path.join(OutputFolder, "classification_report.txt"), "a", encoding="utf-8") as f:
                f.write("\n" + "-"*70 + "\nStatistical Significance Tests\n" + "-"*70 + "\n" + mc_str)

    # --- 7J: Computational Cost ---
    cc_names = list(results.keys())
    fig_cc, (ax_t, ax_p) = plt.subplots(1, 2, figsize=(14,6))
    bar_colors = ["#2E75B6" if n not in DL_names else "#C0504D" for n in cc_names]
    ax_t.barh(cc_names, [results[n]["train_time"] for n in cc_names], color=bar_colors, edgecolor="white")
    ax_p.barh(cc_names, [results[n]["pred_time"] for n in cc_names], color=bar_colors, edgecolor="white")
    ax_t.set(xlabel="Training Time (s)", title="Training Time"); ax_t.grid(True, alpha=0.3, axis="x")
    ax_p.set(xlabel="Prediction Time (ms/sample)", title="Prediction Latency"); ax_p.grid(True, alpha=0.3, axis="x")
    for ax in [ax_t, ax_p]:
        ax.legend(handles=[Patch(facecolor="#2E75B6", label="Classical ML"),
                           Patch(facecolor="#C0504D", label="Deep Learning")], fontsize=10)
    plt.suptitle("Computational Cost Analysis", fontsize=14)
    savefig(os.path.join(OutputFolder, "computational_cost.png"))

# 11. Part8 - Multi-Window Validation Infrastructure
# --------------------------------------------------
window_results = {}
seg_to_label = df_ml.set_index("segment")["Label"].to_dict()
for win_sec in windows_sizes_sec:
    win_len = int(sample_rate * win_sec)
    records_w = []
    for i in range(all_segs.shape[0]):
        lbl_i = seg_to_label.get(i, None)
        if lbl_i is None:
            continue
        for start in range(0, segment_len - win_len + 1, win_len):
            sub = filter_vibration(all_segs[i, start:start+win_len, :])
            feat = extract_features(sub)
            feat["Label"] = lbl_i
            records_w.append(feat)
    df_w = pd.DataFrame(records_w).dropna(subset=ML_features)
    X_w = df_w[ML_features].values
    y_w = le.transform(df_w["Label"].values)
    X_wb, y_wb = smote_balance(X_w, y_w)
    sc_w = StandardScaler()
    Xtr_w, Xte_w, ytr_w, yte_w = train_test_split(
        sc_w.fit_transform(X_wb), y_wb, test_size=0.2, random_state=42, stratify=y_wb)
    win_res = {}
    for mname in ["Logistic Regression", "Random Forest", "Extra Trees", "Gradient Boosting"]:
        if mname not in models: continue
        mdl_w = type(models[mname])(**models[mname].get_params())
        mdl_w.fit(Xtr_w, ytr_w)
        yp_w = mdl_w.predict(Xte_w)
        win_res[mname] = {"acc": accuracy_score(yte_w, yp_w),
                          "f1": f1_score(yte_w, yp_w, average="macro", zero_division=0)}
    window_results[win_sec] = win_res
    print(f" win={win_sec}s: " + " ".join(f"{m}:{v['acc']:.3f}" for m,v in win_res.items()))

if window_results:
    model_names_w   = list(list(window_results.values())[0].keys())
    win_secs        = list(window_results.keys())
    fig_wc, (ax_wa, ax_wf) = plt.subplots(1, 2, figsize=(12,5))
    wc_colors = plt.cm.tab10(np.linspace(0, 0.5, len(model_names_w)))
    for i, mname in enumerate(model_names_w):
        ax_wa.plot(win_secs, [window_results[w][mname]["acc"] for w in win_secs], "o-", color=wc_colors[i], lw=2, label=mname)
        ax_wf.plot(win_secs, [window_results[w][mname]["f1"] for w in win_secs], "o-", color=wc_colors[i], lw=2, label=mname)
    for ax, ylabel, title in [(ax_wa,"Test Accuracy","Accuracy vs Window Size"),
                              (ax_wf,"F1 Macro","F1 Macro vs Window Size")]:
        ax.set(xlabel="Window Size (s)", ylabel=ylabel, title=title)
        ax.set_xticks(win_secs); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    plt.suptitle("Validation Infrastructure - Multi-Window Comparison", fontsize=14)
    savefig(os.path.join(OutputFolder, "window_comparison.png"))

# 12. Part8 - Interactive GPS-Vibration Dashboard
# -----------------------------------------------
dash_rms_a = gps_rms(dash_gps_a, dash_segs_a)
dash_rms_b = gps_rms(dash_gps_b, dash_segs_b)

def build_map(df_gps, rms_vals=None):
    fig = go.Figure()
    if not df_gps.empty:
        step = max(1, len(df_gps)//7200)
        df_disp = df_gps.iloc[::step].copy().reset_index(drop=True)
        disp_idx = np.arange(len(df_gps))[::step]
        lat_rad = np.radians(df_gps["latitude"].mean())
        dist_deg = np.sqrt(df_gps["latitude"].diff()**2 + (df_gps["longitude"].diff() * np.cos(lat_rad))**2)
        threshold = max(dist_deg.quantile(0.95)*10, 0.005)
        jump = dist_deg > threshold
        df_disp.loc[jump, "latitude"] = np.nan
        df_disp.loc[jump, "longitude"] = np.nan
        if rms_vals is not None and len(rms_vals)==len(df_gps):
            rv = rms_vals[disp_idx].copy()
            valid = rv[~np.isnan(rv)]
            vmax = float(np.percentile(valid[valid>0], 95)) if len(valid[valid>0])>0 else 5.0
            rv = np.where(np.isnan(df_disp["latitude"].values), np.nan, rv)
            fig.add_trace(go.Scattermap(
                lat=df_disp["latitude"], lon=df_disp["longitude"], mode="markers",
                marker=dict(size=5, color=rv, colorscale="Plasma", cmin=0, cmax=vmax, opacity=0.85,
                            colorbar=dict(title="RMS<br>(m/s²)", thickness=12, len=0.5, x=1.01)),
                name="GPS Track",
                customdata=np.column_stack([df_disp.index.values, np.round(rv,2)]),
                hovertemplate="GPS %{customdata[0]}<br>Lat:%{lat:.5f}<br>Lon:%{lon:.5f}<br>RMS:%{customdata[1]} m/s²<extra></extra>"))
        else:
            fig.add_trace(go.Scattermap(
                lat=df_disp["latitude"], lon=df_disp["longitude"], mode="markers",
                marker=dict(size=4, color="#0d4d77", opacity=0.7), name="GPS Track",
                customdata=df_disp.index.values,
                hovertemplate="GPS %{customdata}<br>Lat:%{lat:.5f}<br>Lon:%{lon:.5f}<extra></extra>"))
    for cat, style in infra_styles.items():
        sub = df_infra[df_infra["Category"]==cat]
        if len(sub)>0:
            fig.add_trace(go.Scattermap(
                lat=sub["Latitude"], lon=sub["Longitude"], mode="markers",
                marker=dict(size=style["size"], color=style["color"]), name=cat,
                hovertemplate=f"<b>{cat}</b><br>Lat:%{{lat:.5f}}<br>Lon:%{{lon:.5f}}<extra></extra>"))
    clat = df_gps["latitude"].mean() if not df_gps.empty else 60.7
    clon = df_gps["longitude"].mean() if not df_gps.empty else 15.0
    fig.update_layout(map_style="open-street-map",
                      map=dict(center=dict(lat=clat, lon=clon), zoom=8),
                      height=600, margin=dict(r=0, t=0, l=0, b=0),
                      legend=dict(bgcolor="rgba(255, 255, 255, 0.9)", bordercolor="gray", borderwidth=1, x=0, y=1))
    return fig

def empty_vib():
    fig = go.Figure()
    fig.update_layout(title="Vibration Signal - Click a GPS Point on the Map",
                      xaxis_title="Time (s)", yaxis_title="Acceleration (m/s²)",
                      xaxis=dict(range=[0, segment_secs]), height=600)
    return fig

def seg_at(gps_idx, df_gps, segs):
    if segs.size==0 or len(df_gps)==0: return 0
    return int(min(gps_idx * segs.shape[0] / max(len(df_gps), 1), segs.shape[0]-1))

map_a = build_map(dash_gps_a, dash_rms_a)
map_b = build_map(dash_gps_b, dash_rms_b)

app = dash.Dash(__name__)
tab_style = {"fontFamily":"Arial","fontSize":"14px"}
lbl_style = {"padding":"6px 20px"}
app.layout = html.Div([
    html.Div([
        html.H2("Railway Infrastructure & Vibration Dashboard", style={"margin":"0", "fontFamily":"Arial"}),
        html.P(f"Session A: {SESSION_A} ({len(dash_gps_a):,} GPS, {dash_segs_a.shape[0] if dash_segs_a.size>0 else 0} segs) | "
               f"Session B: {SESSION_B} ({len(dash_gps_b):,} GPS, {dash_segs_b.shape[0] if dash_segs_b.size>0 else 0} segs) | "
               f"Infrastructure: {len(df_infra)} pts",
               style={"margin":"4px 0 0 0", "color":"gray", "fontSize":"12px", "fontFamily":"Arial"}),
    ], style={"textAlign":"center", "padding":"10px 0 6px 0", "borderBottom":"1px solid #ddd"}),
    dcc.Tabs(id="tabs", value="A", style=tab_style, children=[
        dcc.Tab(label=f"Session A - {SESSION_A}", value="A", style=lbl_style, selected_style=lbl_style),
        dcc.Tab(label=f"Session B - {SESSION_B}", value="B", style=lbl_style, selected_style=lbl_style),
    ]),
    html.Div([
        html.Div([
            html.P("Click a GPS Point to View Its Vibration Signal",
                   style={"fontFamily":"Arial", "fontSize":"12px","color":"gray","margin":"4px 0 2px 8px"}),
            dcc.Graph(id="map", style={"height":"600px"})
        ], style={"width":"55%","display":"inline-block","verticalAlign":"top"}),
        html.Div([dcc.Graph(id="vib", figure=empty_vib(), style={"height":"600px"})],
                 style={"width":"45%","display":"inline-block","verticalAlign":"top"}),      
    ]),
    html.Div(id="info", style={"textAlign":"center","padding":"6px","fontFamily":"Arial",
                               "fontSize":"13px","color":"gray","borderTop":"1px solid #eee"})
])
@app.callback(Output("map","figure"), Input("tabs","value"))
def switch_tab(tab): return map_a if tab=="A" else map_b

@app.callback(Output("vib","figure"), Output("info","children"),
              Input("map", "clickData"), State("tabs","value"))
def update_vib(clickData, tab):
    if clickData is None:
        return empty_vib(), "Click a GPS Point on the Map to View Its Vibration Signal."
    pt = clickData["points"][0]
    if pt.get("curveNumber", -1) != 0:
        return empty_vib(), "Click a GPS Point."
    df_gps = dash_gps_a if tab=="A" else dash_gps_b
    segs = dash_segs_a if tab=="A" else dash_segs_b
    sess = SESSION_A if tab=="A" else SESSION_B
    step = max(1, len(df_gps)//7200)
    gps_i = min(int(pt["pointNumber"])*step, len(df_gps)-1)
    if segs.size==0: return empty_vib(), "No Vibration Data Loaded."
    si = seg_at(gps_i, df_gps, segs)
    seg = segs[si]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=time_axis, y=seg[:,0], mode="lines",
                             name="CH1 Left Rail", line=dict(color="#AA196D", width=1)))
    fig.add_trace(go.Scatter(x=time_axis, y=seg[:,1], mode="lines",
                             name="CH2 Right Rail", line=dict(color="#2B6CA1", width=1)))
    fig.update_layout(title=f"Vibration - {sess} - GPS {gps_i} → Seg {si}/{segs.shape[0]-1}",
                      xaxis_title="Time (s)", yaxis_title="Acceleration (m/s²)",
                      xaxis=dict(range=[0, segment_secs]), legend=dict(x=0,y=1), height=600)
    row = df_gps.iloc[gps_i]
    if pd.isna(row["latitude"]):
        non_nan = df_gps["latitude"].dropna()
        if len(non_nan)==0: return empty_vib(), "No Valid GPS Coordinates."
        row = df_gps.iloc[non_nan.index[(non_nan.index - gps_i).abs().argmin()]]
    lat, lon = float(row["latitude"]), float(row["longitude"])
    nearby = df_infra.copy()
    lat_rad = np.radians(lat)
    nearby["d"] = np.sqrt((nearby.Latitude-lat)**2 + ((nearby.Longitude-lon) * np.cos(lat_rad))**2)
    close = nearby[nearby.d < 0.02]
    ns = (" | Nearby: " + ",".join(f"{r.Category} ({r.Latitude:.4f}, {r.Longitude:.4f})"
                                   for _,r in close.iterrows())) if len(close) else ""
    return fig, f"Session {tab}: {sess} | GPS {gps_i} | Lat:{lat:.5f}, {lon:.5f} | Seg {si}/{segs.shape[0]-1}{ns}"

# 13. RUN
# -------
print(f"\nAll Outputs → {OutputFolder}")
print(f"Labels: {df_all.Label.value_counts().to_dict()}")
print("Dashboard → http://127.0.0.1:8060")

if __name__== "__main__":
    app.run(debug=False, port=8060)