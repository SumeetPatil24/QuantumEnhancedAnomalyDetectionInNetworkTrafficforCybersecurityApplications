# =========================
# Network Anomaly Detection with a "Simple" XY QNN (PennyLane, torch-free)
# Reproduces the paper's pipeline with FAST and FULL presets.
# =========================

import os, math, pathlib, random
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as onp                 # ordinary NumPy (for utility)
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix, classification_report

import pennylane as qml
from pennylane import numpy as np   # autograd-backed NumPy for QNode + optimizer

# -------------------------
# 0) Config & paths  <<< SET YOUR DATA PATH HERE >>>
# -------------------------
SEED = 123
random.seed(SEED); onp.random.seed(SEED); np.random.seed(SEED)

DATA_PATH = "/content/NF-UNSW-NB15.parquet"   # <- change if your filename differs (.parquet or .csv)
OUT = "/content/outputs"; os.makedirs(OUT, exist_ok=True)

# FAST vs FULL presets (you can switch later)
FAST_MODE   = True             # True = faster run for Colab; False = full-paper scale
L           = 2 if FAST_MODE else 6     # XY layers (paper best = 6)
use_adam    = True if FAST_MODE else False
LR          = 0.02
BATCH_SIZE  = 64 if FAST_MODE else 32
EPOCHS      = 6  if FAST_MODE else 30

MAX_TRAIN_SAMPLES = 30000      # used only in FAST mode (balanced total)
MAX_TEST_SAMPLES  = 6000       # used only in FAST mode (balanced total)

# Optional: use the faster simulator
dev = qml.device("lightning.qubit", wires=9)  # 8 features + 1 result qubit = 9
# If lightning is unavailable, fall back to: dev = qml.device("default.qubit", wires=9)

# -------------------------
# 1) Load data (parquet or csv)
# -------------------------
def load_any_df(path):
    ext = pathlib.Path(path).suffix.lower()
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext in [".csv", ".txt"]:
        return pd.read_csv(path)
    try:
        return pd.read_parquet(path)
    except:
        return pd.read_csv(path)

df = load_any_df(DATA_PATH)
print("Loaded shape:", df.shape)
print("Columns sample:", list(df.columns)[:40])

# Map FLOW_DURATION_MILLISECONDS -> FLOW_DURATION (helps auto-mapping)
if "FLOW_DURATION_MILLISECONDS" in df.columns and "FLOW_DURATION" not in df.columns:
    df["FLOW_DURATION"] = df["FLOW_DURATION_MILLISECONDS"]

# -------------------------
# 2) Select the 8 NetFlow features (auto-map to canonical names)
# -------------------------
CANDIDATE_MAPS = [
    {"proto_ipv4":"proto_ipv4","l7_proto":"l7_proto","tcp_flags":"tcp_flags","out_pkts":"out_pkts",
     "in_pkts":"in_pkts","in_bytes":"in_bytes","out_bytes":"out_bytes","flow_duration":"flow_duration"},
    {"PROTOCOL":"proto_ipv4","L7_PROTO":"l7_proto","TCP_FLAGS":"tcp_flags","OUT_PKTS":"out_pkts",
     "IN_PKTS":"in_pkts","IN_BYTES":"in_bytes","OUT_BYTES":"out_bytes",
     "FLOW_DURATION":"flow_duration","FLOW_DURATION_MILLISECONDS":"flow_duration"},
    {"protocol":"proto_ipv4","l7proto":"l7_proto","tcpflags":"tcp_flags","outpackets":"out_pkts",
     "inpackets":"in_pkts","bytes_in":"in_bytes","bytes_out":"out_bytes","duration":"flow_duration"},
    {"Protocol":"proto_ipv4","L7_Proto":"l7_proto","TCP_Flags":"tcp_flags","Out_Pkts":"out_pkts",
     "In_Pkts":"in_pkts","In_Bytes":"in_bytes","Out_Bytes":"out_bytes","Flow_Duration":"flow_duration"},
]
FEATURES = ["proto_ipv4","l7_proto","tcp_flags","out_pkts","in_pkts","in_bytes","out_bytes","flow_duration"]
LABEL_COL_CANDIDATES = ["label","Label","malicious","is_malicious","attack","Attack","target","class","y"]

def find_ci(df, name):
    low = name.lower()
    for c in df.columns:
        if c.lower() == low: return c
    return None

def auto_map_columns(df):
    for m in CANDIDATE_MAPS:
        ok, mapping = True, {}
        for src, canon in m.items():
            real = find_ci(df, src)
            if real is None: ok=False; break
            mapping[real] = canon
        if ok: return mapping
    # heuristic fallback
    guesses = {
        "proto_ipv4":["proto_ipv4","protocol"],
        "l7_proto":["l7_proto","l7","layer7"],
        "tcp_flags":["tcp_flags","flags"],
        "out_pkts":["out_pkts","outpackets","opkts","l4_out_pkts","L4_OUT_PKTS"],
        "in_pkts":["in_pkts","inpackets","ipkts","l4_in_pkts","L4_IN_PKTS"],
        "in_bytes":["in_bytes","ibytes","bytes_in","IN_BYTES"],
        "out_bytes":["out_bytes","obytes","bytes_out","OUT_BYTES"],
        "flow_duration":["flow_duration","duration","FLOW_DURATION"],
    }
    mapping = {}
    for canon, keys in guesses.items():
        found = None
        for k in keys:
            r = find_ci(df, k)
            if r: found = r; break
        if found is None:
            raise ValueError(f"Missing required feature: {canon}. Rename columns or extend mappings.")
        mapping[found] = canon
    return mapping

real_to_canon = auto_map_columns(df)
cdf = pd.DataFrame({canon: df[real] for real, canon in real_to_canon.items()})

# -------------------------
# 3) Label detection → 0/1 → ±1 (for hinge)
# -------------------------
label_col = None
for c in LABEL_COL_CANDIDATES:
    r = find_ci(df, c)
    if r is not None: label_col = r; break
if label_col is None:
    for c in df.columns:
        if df[c].nunique()==2 and any(k in c.lower() for k in ["label","attack","mal","target","class","y"]):
            label_col = c; break
if label_col is None:
    raise ValueError("Could not detect label column. Add its exact name to LABEL_COL_CANDIDATES.")

y_raw = df[label_col]
if y_raw.dtype == bool:
    y01 = y_raw.astype(int)
else:
    try:
        y01 = y_raw.astype(int)
        if not set(onp.unique(y01)) <= {0,1}: raise ValueError()
    except:
        mapping = {}
        for u in onp.unique(y_raw):
            s = str(u).lower()
            mapping[u] = 1 if ("attack" in s or "mal" in s or "anom" in s or s in {"1","true"}) else 0
        y01 = y_raw.map(mapping).astype(int)

cdf["label01"] = y01
print("Label distribution:\n", cdf["label01"].value_counts())

# -------------------------
# 4) Balance classes (paper), then 85/15 split
# -------------------------
maj = cdf[cdf["label01"]==0]; minr = cdf[cdf["label01"]==1]
n = min(len(maj), len(minr))
maj_b = resample(maj, replace=False, n_samples=n, random_state=SEED)
min_b = resample(minr, replace=False, n_samples=n, random_state=SEED)
bdf = pd.concat([maj_b, min_b], axis=0).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
print("Balanced shape:", bdf.shape)

# FAST subsample (optional)
if FAST_MODE:
    want_train = MAX_TRAIN_SAMPLES//2
    want_test  = MAX_TEST_SAMPLES//2
    b0 = bdf[bdf["label01"]==0]
    b1 = bdf[bdf["label01"]==1]
    tr0 = resample(b0, replace=False, n_samples=min(want_train, len(b0)//2), random_state=SEED)
    tr1 = resample(b1, replace=False, n_samples=min(want_train, len(b1)//2), random_state=SEED)
    te0 = resample(b0.drop(tr0.index, errors="ignore"), replace=False, n_samples=min(want_test, len(b0)//2), random_state=SEED+1)
    te1 = resample(b1.drop(tr1.index, errors="ignore"), replace=False, n_samples=min(want_test, len(b1)//2), random_state=SEED+1)
    bdf_fast = pd.concat([tr0, tr1, te0, te1]).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    train_df, test_df = train_test_split(bdf_fast, test_size=len(te0)+len(te1), random_state=1, stratify=bdf_fast["label01"])
else:
    train_df, test_df = train_test_split(bdf, test_size=0.15, random_state=1, stratify=bdf["label01"])

print("Train:", train_df.shape, "Test:", test_df.shape)

# -------------------------
# 5) Angle encoding to [0, π] with ≥0.25° granularity (cached)
#    - few uniques (≤32): categorical spacing across [0,π]
#    - else: percentile binning
# -------------------------
MIN_STEP_DEG = 0.25
MIN_STEP_RAD = math.radians(MIN_STEP_DEG)

def build_angle_projector(series, max_bins=100):
    vals = series.dropna().values
    uniq = onp.unique(vals)
    if len(uniq) <= 32:
        uniq_sorted = onp.sort(uniq)
        k = len(uniq_sorted)
        if k == 1:
            return lambda arr: onp.zeros_like(arr, dtype=float)
        step = max(math.pi/(k-1), MIN_STEP_RAD)
        lut = {val: min(i*step, math.pi) for i, val in enumerate(uniq_sorted)}
        def proj(arr):
            return onp.array([lut.get(v, 0.0) for v in arr], dtype=float)
        return proj
    else:
        qs = onp.linspace(0,100,num=min(max_bins,100)+1)
        cuts = onp.unique(onp.percentile(vals, qs))
        cuts[0] = -onp.inf; cuts[-1] = onp.inf
        bins = len(cuts)-1
        step = max(math.pi/bins, MIN_STEP_RAD)
        def proj(arr):
            idx = onp.searchsorted(cuts, arr, side="right")-1
            idx = onp.clip(idx, 0, bins-1)
            return onp.minimum(idx*step, math.pi).astype(float)
        return proj

projectors = {f: build_angle_projector(train_df[f]) for f in FEATURES}

def df_to_angles_and_labels(df_part):
    X_raw = df_part[FEATURES].values.astype(float)
    angles = onp.column_stack([projectors[f](X_raw[:,j]) for j,f in enumerate(FEATURES)])
    y01 = df_part["label01"].values.astype(int)
    ypm = onp.where(y01==1, 1.0, -1.0).astype(onp.float32)   # ±1 labels for hinge
    return angles, y01, ypm

Xtr_ang, ytr01, ytr_pm = df_to_angles_and_labels(train_df)
Xte_ang, yte01, yte_pm = df_to_angles_and_labels(test_df)

# -------------------------
# 6) Build the "Simple" XY QNN
#    - 8 feature qubits + 1 result qubit
#    - State prep: RX(theta_j) per feature; result in |−⟩ (H then Z)
#    - L layers of IsingXX+IsingYY on a set of pairs (all features ↔ result)
#    - Readout: ⟨X⟩ on result qubit
# -------------------------
n_features = len(FEATURES)
feature_wires = list(range(n_features))
res_wire = n_features
# device already defined with 9 wires

def build_pairs_all_to_all():
    pairs = []
    for fq in feature_wires:
        pairs.append((fq, res_wire))
    # (optional) you can also add feature-feature chain, but we skip it for speed
    return pairs

pairs = build_pairs_all_to_all()
pairs_len = len(pairs)

@qml.qnode(dev, interface="autograd")
def qnode_from_angles(theta_vec, thetas):
    # theta_vec: (8,) angles already in [0,π]
    for i in range(n_features):
        qml.RX(theta_vec[i], wires=feature_wires[i])
    qml.H(res_wire); qml.PauliZ(res_wire)  # |−⟩
    for l in range(L):
        xx = thetas[l,0]; yy = thetas[l,1]
        for k,(a,b) in enumerate(pairs):
            qml.IsingXX(xx[k], wires=[a,b])
            qml.IsingYY(yy[k], wires=[a,b])
    return qml.expval(qml.PauliX(res_wire))

# init params near 0
thetas = 0.01 * np.random.randn(L, 2, pairs_len)

# -------------------------
# 7) Hinge training loop (mini-batches)
# -------------------------
def hinge_loss_batch(params, Xb_ang, ypm_b):
    outs = [qnode_from_angles(Xb_ang[i], params) for i in range(len(Xb_ang))]
    outs = np.stack(outs)  # autograd array
    return np.mean(np.maximum(0.0, 1.0 - ypm_b*outs))

def iterate_minibatches(X, y, bs):
    idx = onp.arange(len(X)); onp.random.shuffle(idx)
    for i in range(0, len(idx), bs):
        sel = idx[i:i+bs]
        yield X[sel], y[sel]

opt = qml.AdamOptimizer(stepsize=LR) if use_adam else qml.GradientDescentOptimizer(stepsize=LR)
params = thetas
hist_train, hist_val = [], []

for ep in range(EPOCHS):
    if not use_adam:
        opt.stepsize = LR * (1.0 / (1.0 + 0.001*ep))  # SGD decay, per paper
    losses = []
    for Xb, yb in iterate_minibatches(Xtr_ang, ytr_pm, BATCH_SIZE):
        Xb_ag = np.array(Xb); yb_ag = np.array(yb)
        params = opt.step(lambda p: hinge_loss_batch(p, Xb_ag, yb_ag), params)
        losses.append(hinge_loss_batch(params, Xb_ag, yb_ag))
    val_loss = hinge_loss_batch(params, np.array(Xte_ang), np.array(yte_pm))
    hist_train.append(float(onp.mean([float(l) for l in losses])))
    hist_val.append(float(val_loss))
    print(f"Epoch {ep+1}/{EPOCHS}  train_hinge={hist_train[-1]:.4f}  val_hinge={hist_val[-1]:.4f}")

# -------------------------
# 8) Evaluation: metrics + plots + certainty factor
# -------------------------
def predict_scores(params, X_ang):
    return onp.array([qnode_from_angles(row, params) for row in X_ang])  # ⟨X⟩ in [-1,1]

scores = predict_scores(params, Xte_ang)
ypm_pred = onp.where(scores >= 0, 1.0, -1.0)
y_pred = (ypm_pred == 1.0).astype(int)
y_true = yte01

f1 = f1_score(y_true, y_pred, zero_division=0)
prec = precision_score(y_true, y_pred, zero_division=0)
rec = recall_score(y_true, y_pred, zero_division=0)
print(f"\nF1={f1:.4f}  Precision={prec:.4f}  Recall={rec:.4f}")
print(classification_report(y_true, y_pred, digits=4))

cm = confusion_matrix(y_true, y_pred)
plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cbar=False)
plt.title("Confusion Matrix (QNN)")
plt.xlabel("Predicted"); plt.ylabel("True")
plt.tight_layout(); plt.savefig(f"{OUT}/confusion_matrix.png", dpi=160); plt.show()

plt.figure()
plt.plot(hist_train, label="train"); plt.plot(hist_val, label="val")
plt.legend(); plt.title("Hinge Loss"); plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.tight_layout(); plt.savefig(f"{OUT}/learning_curve_loss.png", dpi=160); plt.show()

# Certainty factor C aligned to ground truth (paper): C = e if y=+1 else −e
e = scores
C_aligned = onp.where(y_true==1, e, -e)

plt.figure()
sns.kdeplot(C_aligned, fill=True)
plt.axvline(0.0, color='k', linestyle='--', linewidth=1)
plt.title("Certainty Factor (aligned to ground-truth)")
plt.xlabel("C (−1…1)")
plt.tight_layout(); plt.savefig(f"{OUT}/certainty_factor_kde.png", dpi=160); plt.show()

correct_mask = (y_pred == y_true)
plt.figure()
sns.histplot(C_aligned[correct_mask], bins=40, stat="count", alpha=0.6, label="Correct")
sns.histplot(C_aligned[~correct_mask], bins=40, stat="count", alpha=0.6, label="Wrong")
plt.axvline(0.0, color='k', linestyle='--', linewidth=1)
plt.legend(); plt.title("Certainty vs Correctness"); plt.xlabel("C (−1…1)")
plt.tight_layout(); plt.savefig(f"{OUT}/certainty_vs_correctness.png", dpi=160); plt.show()

# -------------------------
# 9) Save a text diagram of a trained circuit for one sample
# -------------------------
def draw_one(theta_vec, params):
    drawer = qml.draw(lambda x_in, th: qnode_from_angles(x_in, th))
    return drawer(theta_vec, params)

try:
    circ_txt = draw_one(Xtr_ang[0], params)
    with open(f"{OUT}/qnn_circuit.txt","w") as f:
        f.write(str(circ_txt))
    print("Saved circuit text to:", f"{OUT}/qnn_circuit.txt")
except Exception as ex:
    print("Circuit draw skipped:", ex)

print("\nArtifacts saved in:", OUT)
