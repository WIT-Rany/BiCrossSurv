import os
import numpy as np
import pandas as pd
from scipy import stats

# =========================
# 1. 璺緞閰嶇疆
# =========================
INPUT_PATH = "/path/to/clinical_table.xlsx"
OUT_DIR = "outcome/baseline_table"
os.makedirs(OUT_DIR, exist_ok=True)

OUT_CSV = os.path.join(OUT_DIR, "baseline_characteristics_table.csv")
OUT_XLSX = os.path.join(OUT_DIR, "baseline_characteristics_table.xlsx")


# =========================
# 2. 宸ュ叿鍑芥暟
# =========================
def read_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    elif ext == ".csv":
        return pd.read_csv(path)
    elif ext == ".parquet":
        return pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: {path}")


def find_col(df, candidates):
    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        cand_lower = str(cand).strip().lower()
        if cand_lower in cols_lower:
            return cols_lower[cand_lower]
    return None


def to_numeric(series):
    return pd.to_numeric(series, errors="coerce")


def format_mean_sd(x):
    x = pd.to_numeric(x, errors="coerce").dropna()
    if len(x) == 0:
        return "NA"
    return f"{x.mean():.1f} 卤 {x.std(ddof=1):.1f}"


def format_median_only(x):
    x = pd.to_numeric(x, errors="coerce").dropna()
    if len(x) == 0:
        return "NA"
    return f"{x.median():.1f}"


def format_count_pct(mask, total_n):
    n = int(mask.sum())
    pct = 100.0 * n / total_n if total_n > 0 else 0.0
    return f"{n} ({pct:.1f}%)"


def pvalue_to_str(p):
    if p is None or pd.isna(p):
        return ""
    if p < 0.001:
        return f"{p:.3e}"
    return f"{p:.3f}"


def safe_ttest(x1, x0):
    x1 = pd.to_numeric(x1, errors="coerce").dropna()
    x0 = pd.to_numeric(x0, errors="coerce").dropna()
    if len(x1) < 2 or len(x0) < 2:
        return np.nan
    try:
        _, p = stats.ttest_ind(x1, x0, equal_var=False, nan_policy="omit")
        return p
    except Exception:
        return np.nan


def safe_mannwhitney(x1, x0):
    x1 = pd.to_numeric(x1, errors="coerce").dropna()
    x0 = pd.to_numeric(x0, errors="coerce").dropna()
    if len(x1) == 0 or len(x0) == 0:
        return np.nan
    try:
        _, p = stats.mannwhitneyu(x1, x0, alternative="two-sided")
        return p
    except Exception:
        return np.nan


def safe_chi2(df_sub, group_col, value_col):
    tab = pd.crosstab(df_sub[group_col], df_sub[value_col])
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return np.nan
    try:
        _, p, _, _ = stats.chi2_contingency(tab)
        return p
    except Exception:
        return np.nan


# =========================
# 3. T / N / M 鏄犲皠鍑芥暟锛堟寜浣犵殑琛ㄥ疄闄呮牸寮忎慨姝ｏ級
# =========================
def map_t_stage(x):
    """
    2, 2a, 2c -> T2
    3, 3a, 3b -> T3
    4 -> T4
    """
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower().replace(" ", "")

    if s in ["2", "2a", "2b", "2c"]:
        return "T2"
    if s in ["3", "3a", "3b", "3c"]:
        return "T3"
    if s in ["4", "4a", "4b"]:
        return "T4"

    # 濡傛灉鍘熸湰灏卞啓鎴?T2/T3/T4
    if s.startswith("t2"):
        return "T2"
    if s.startswith("t3"):
        return "T3"
    if s.startswith("t4"):
        return "T4"

    return np.nan


def map_n_stage(x):
    """
    0 -> N0
    1 -> N1
    """
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower().replace(" ", "")
    if s in ["0", "0.0", "n0"]:
        return "N0"
    if s in ["1", "1.0", "n1"]:
        return "N1"
    return np.nan


def map_m_stage(x):
    """
    0 / 0.0 -> M0
    1 / 1.0 -> M1
    """
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower().replace(" ", "")
    if s in ["0", "0.0", "m0"]:
        return "M0"
    if s in ["1", "1.0", "m1"]:
        return "M1"
    return np.nan


# =========================
# 4. 璇诲彇骞惰瘑鍒垪
# =========================
df = read_table(INPUT_PATH)

time_col = find_col(df, ["time", "Time"])
status_col = find_col(df, ["status", "Status"])
age_col = find_col(df, ["Age", "骞撮緞"])
gleason_col = find_col(df, ["Gleason", "gleason"])
t_col = find_col(df, ["T", "t"])
n_col = find_col(df, ["N", "n"])
m_col = find_col(df, ["M", "m"])

if time_col is None or status_col is None:
    raise ValueError(f"Cannot find time/status columns. Current columns: {df.columns.tolist()}")

df = df.copy()
df["time"] = to_numeric(df[time_col])
df["status"] = to_numeric(df[status_col])
df = df.dropna(subset=["time", "status"]).reset_index(drop=True)

# 骞撮緞
if age_col is not None:
    df["Age_num"] = to_numeric(df[age_col])
else:
    df["Age_num"] = np.nan

# Gleason
if gleason_col is not None:
    df["Gleason_num"] = to_numeric(df[gleason_col])
else:
    df["Gleason_num"] = np.nan

# T/N/M
if t_col is not None:
    df["T_stage"] = df[t_col].map(map_t_stage)
else:
    df["T_stage"] = np.nan

if n_col is not None:
    df["N_stage"] = df[n_col].map(map_n_stage)
else:
    df["N_stage"] = np.nan

if m_col is not None:
    df["M_stage"] = df[m_col].map(map_m_stage)
else:
    df["M_stage"] = np.nan

# follow-up 杞湀
df["followup_months"] = df["time"] / 30.4375

# 浜嬩欢 / 鍒犲け
event_df = df[df["status"] == 1].copy()
censor_df = df[df["status"] == 0].copy()

N_total = len(df)
N_event = len(event_df)
N_censor = len(censor_df)

# =========================
# 5. 缁勮琛?# =========================
rows = []

def add_row(characteristics, total_val="", event_val="", censor_val="", p_val=""):
    rows.append({
        "Characteristics": characteristics,
        f"Total Cohort (N = {N_total})": total_val,
        f"Event / PCSM (N = {N_event})": event_val,
        f"Censored (N = {N_censor})": censor_val,
        "P value": p_val
    })

# ---- Age
p_age = safe_ttest(event_df["Age_num"], censor_df["Age_num"])
add_row(
    "Age (years), mean 卤 SD",
    format_mean_sd(df["Age_num"]),
    format_mean_sd(event_df["Age_num"]),
    format_mean_sd(censor_df["Age_num"]),
    pvalue_to_str(p_age)
)

# ---- Follow-up
p_fu = safe_mannwhitney(event_df["followup_months"], censor_df["followup_months"])
add_row(
    "Follow-up time (months), median",
    format_median_only(df["followup_months"]),
    format_median_only(event_df["followup_months"]),
    format_median_only(censor_df["followup_months"]),
    pvalue_to_str(p_fu)
)

# ---- Gleason
gleason_levels = [6, 7, 8, 9, 10]
tmp_g = df.dropna(subset=["Gleason_num"]).copy()
p_gleason = safe_chi2(tmp_g, "status", "Gleason_num")
add_row(
    "Gleason score, n (%)",
    "",
    "",
    "",
    pvalue_to_str(p_gleason)
)
for g in gleason_levels:
    add_row(
        f"    {g}",
        format_count_pct(df["Gleason_num"] == g, N_total),
        format_count_pct(event_df["Gleason_num"] == g, N_event),
        format_count_pct(censor_df["Gleason_num"] == g, N_censor),
        ""
    )

# ---- T stage
tmp_t = df.dropna(subset=["T_stage"]).copy()
p_t = safe_chi2(tmp_t, "status", "T_stage")
add_row(
    "Clinical T stage, n (%)",
    "",
    "",
    "",
    pvalue_to_str(p_t)
)
for lv in ["T2", "T3", "T4"]:
    add_row(
        f"    {lv}",
        format_count_pct(df["T_stage"] == lv, N_total),
        format_count_pct(event_df["T_stage"] == lv, N_event),
        format_count_pct(censor_df["T_stage"] == lv, N_censor),
        ""
    )

# ---- N stage
tmp_n = df.dropna(subset=["N_stage"]).copy()
p_n = safe_chi2(tmp_n, "status", "N_stage")
add_row(
    "Clinical N stage, n (%)",
    "",
    "",
    "",
    pvalue_to_str(p_n)
)
for lv in ["N0", "N1"]:
    add_row(
        f"    {lv}",
        format_count_pct(df["N_stage"] == lv, N_total),
        format_count_pct(event_df["N_stage"] == lv, N_event),
        format_count_pct(censor_df["N_stage"] == lv, N_censor),
        ""
    )

# ---- M stage
tmp_m = df.dropna(subset=["M_stage"]).copy()
p_m = safe_chi2(tmp_m, "status", "M_stage")
add_row(
    "Clinical M stage, n (%)",
    "",
    "",
    "",
    pvalue_to_str(p_m)
)
for lv in ["M0", "M1"]:
    add_row(
        f"    {lv}",
        format_count_pct(df["M_stage"] == lv, N_total),
        format_count_pct(event_df["M_stage"] == lv, N_event),
        format_count_pct(censor_df["M_stage"] == lv, N_censor),
        ""
    )

# =========================
# 6. 淇濆瓨
# =========================
table_df = pd.DataFrame(rows)
table_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

try:
    table_df.to_excel(OUT_XLSX, index=False)
except Exception as e:
    print(f"[INFO] Excel export skipped: {e}")

print("Done.")
print(f"Saved CSV to: {OUT_CSV}")
print(f"Saved XLSX to: {OUT_XLSX}")
print(table_df)
