import os
import json
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from sklearn.ensemble import ExtraTreesRegressor
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings("ignore")


# =========================================================
# 1. 基础函数
# =========================================================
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


def normalize_id(x):
    if pd.isna(x):
        return ""
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, float):
        if float(x).is_integer():
            return str(int(x))
        return str(x).strip()
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def find_col(df, candidates):
    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if str(cand).strip().lower() in cols_lower:
            return cols_lower[str(cand).strip().lower()]
    return None


def safe_numeric(x):
    return pd.to_numeric(x, errors="coerce")


def map_t_stage(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower().replace(" ", "")
    if s in ["2", "2a", "2b", "2c"]:
        return 2.0
    if s in ["3", "3a", "3b", "3c"]:
        return 3.0
    if s in ["4", "4a", "4b"]:
        return 4.0
    if s.startswith("t2"):
        return 2.0
    if s.startswith("t3"):
        return 3.0
    if s.startswith("t4"):
        return 4.0
    return np.nan


def zscore_series(s):
    s = pd.Series(s, dtype=float)
    std = s.std()
    if std is None or std < 1e-12:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - s.mean()) / std


# =========================================================
# 2. 细胞特征分组（与当前主模型逻辑保持一致）
# =========================================================
def build_cell_groups(cell_cols):
    groups = {
        "Cell spatial/location": [],
        "Cell count/mask": [],
        "Cell shape/size": [],
        "Cell gray statistics": [],
        "Cell color/texture": [],
        "Cell other": [],
    }

    shape_keywords = [
        "area", "perimeter", "major", "minor", "ecc", "eccentricity",
        "circular", "circularity", "solidity", "extent", "diameter",
        "bbox", "compact", "round"
    ]
    color_keywords = [
        "rgb", "hsv", "lab", "texture", "entropy", "contrast",
        "energy", "homogeneity", "correlation"
    ]
    gray_keywords = ["gray", "intensity"]

    for col in cell_cols:
        c = col.lower()

        if c.startswith("x_") or c.startswith("y_"):
            groups["Cell spatial/location"].append(col)
        elif "n_cells" in c or "has_mask" in c:
            groups["Cell count/mask"].append(col)
        elif any(k in c for k in shape_keywords):
            groups["Cell shape/size"].append(col)
        elif any(k in c for k in gray_keywords):
            groups["Cell gray statistics"].append(col)
        elif any(k in c for k in color_keywords):
            groups["Cell color/texture"].append(col)
        else:
            groups["Cell other"].append(col)

    # 删除空组
    groups = {k: v for k, v in groups.items() if len(v) > 0}
    return groups


# =========================================================
# 3. 数据准备
# =========================================================
def prepare_merged_dataframe(clinical_path, cell_feat_path, oof_path):
    cli_df = read_table(clinical_path)
    cell_df = read_table(cell_feat_path)
    oof_df = read_table(oof_path)

    cli_df["ID"] = cli_df["ID"].map(normalize_id)
    cell_df["ID"] = cell_df["ID"].map(normalize_id)
    oof_df["ID"] = oof_df["ID"].map(normalize_id)

    age_col = find_col(cli_df, ["Age", "年龄"])
    t_col = find_col(cli_df, ["T"])
    n_col = find_col(cli_df, ["N"])
    m_col = find_col(cli_df, ["M"])
    gleason_col = find_col(cli_df, ["Gleason"])
    time_col = find_col(cli_df, ["time"])
    status_col = find_col(cli_df, ["status"])

    if any(x is None for x in [age_col, t_col, n_col, m_col, gleason_col, time_col, status_col]):
        raise ValueError(f"Clinical columns missing. Current columns: {cli_df.columns.tolist()}")

    cli_df["Age"] = safe_numeric(cli_df[age_col])
    cli_df["T"] = cli_df[t_col].map(map_t_stage)
    cli_df["N"] = safe_numeric(cli_df[n_col])
    cli_df["M"] = safe_numeric(cli_df[m_col])
    cli_df["Gleason"] = safe_numeric(cli_df[gleason_col])
    cli_df["time"] = safe_numeric(cli_df[time_col])
    cli_df["status"] = safe_numeric(cli_df[status_col])

    clinical_cols = ["Age", "T", "N", "M", "Gleason"]

    raw_cell_cols = [c for c in cell_df.columns if c != "ID"]
    cell_cols = []
    for c in raw_cell_cols:
        c_low = c.lower()
        if "case_id" in c_low:
            continue
        if c_low in {"id", "patient_id", "slide_id", "case_id"}:
            continue
        cell_cols.append(c)

    df = cli_df[["ID", "time", "status"] + clinical_cols].merge(cell_df[["ID"] + cell_cols], on="ID", how="inner")
    df = df.merge(oof_df[["ID", "risk"]], on="ID", how="inner")

    for col in clinical_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    keep_cell_cols = []
    for col in cell_cols:
        na_ratio = df[col].isna().mean()
        if na_ratio <= 0.30:
            keep_cell_cols.append(col)
    cell_cols = keep_cell_cols

    for col in cell_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    df = df.dropna(subset=["time", "status", "risk"] + clinical_cols + cell_cols).reset_index(drop=True)

    cell_groups = build_cell_groups(cell_cols)

    return df, clinical_cols, cell_cols, cell_groups


# =========================================================
# 4. surrogate model
# =========================================================
def build_surrogate(model_type="auto", random_state=42):
    if model_type in ["xgb", "auto"]:
        try:
            from xgboost import XGBRegressor
            model = XGBRegressor(
                n_estimators=300,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_alpha=0.0,
                reg_lambda=1.0,
                objective="reg:squarederror",
                random_state=random_state,
                n_jobs=8,
            )
            return model, "xgboost"
        except Exception:
            if model_type == "xgb":
                raise

    model = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=8,
    )
    return model, "extra_trees"


def compute_cv_fidelity(X, y, model_type="auto", n_splits=5, random_state=42):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    y_pred = np.zeros(len(y), dtype=float)

    for train_idx, test_idx in kf.split(X):
        model, used_type = build_surrogate(model_type=model_type, random_state=random_state)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        y_pred[test_idx] = model.predict(X.iloc[test_idx])

    r2 = r2_score(y, y_pred)
    pearson_r, pearson_p = pearsonr(y, y_pred)
    spearman_r, spearman_p = spearmanr(y, y_pred)

    metrics = {
        "surrogate_type": used_type,
        "n_samples": len(y),
        "r2_cv": float(r2),
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_r": float(spearman_r),
        "spearman_p": float(spearman_p),
    }
    return y_pred, metrics


# =========================================================
# 5. SHAP 聚合
# =========================================================
def make_group_display_values(df, clinical_cols, cell_groups):
    display_df = pd.DataFrame(index=df.index)

    # 临床变量保留原始值
    for c in clinical_cols:
        display_df[c] = df[c].astype(float)

    # 细胞组：用组内 z-score 后均值作为 group display value
    for gname, cols in cell_groups.items():
        z_mat = []
        for c in cols:
            z_mat.append(zscore_series(df[c]))
        z_mat = np.vstack([s.values for s in z_mat]).T
        display_df[gname] = z_mat.mean(axis=1)

    return display_df


def aggregate_shap_values(shap_values, feature_names, clinical_cols, cell_groups):
    feat_to_idx = {f: i for i, f in enumerate(feature_names)}

    group_order = []
    group_values = []

    # 临床变量逐个保留
    for c in clinical_cols:
        group_order.append(c)
        idx = feat_to_idx[c]
        group_values.append(shap_values[:, idx])

    # 细胞组按组求和
    for gname, cols in cell_groups.items():
        group_order.append(gname)
        idxs = [feat_to_idx[c] for c in cols if c in feat_to_idx]
        if len(idxs) == 0:
            group_values.append(np.zeros(shap_values.shape[0], dtype=float))
        else:
            group_values.append(shap_values[:, idxs].sum(axis=1))

    group_shap = np.vstack(group_values).T
    group_shap_df = pd.DataFrame(group_shap, columns=group_order)
    return group_shap_df, group_order


# =========================================================
# 6. 作图
# =========================================================
def plot_fidelity_scatter(y_true, y_pred, metrics, out_path):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.7)
    mn = min(np.min(y_true), np.min(y_pred))
    mx = max(np.max(y_true), np.max(y_pred))
    plt.plot([mn, mx], [mn, mx], linestyle="--")
    plt.xlabel("Bi-CrossSurv risk")
    plt.ylabel("Surrogate-predicted risk")
    plt.title("Surrogate fidelity")
    text = (
        f"R² = {metrics['r2_cv']:.3f}\n"
        f"Pearson r = {metrics['pearson_r']:.3f}\n"
        f"Spearman ρ = {metrics['spearman_r']:.3f}"
    )
    plt.text(0.05, 0.95, text, transform=plt.gca().transAxes, va="top")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_group_bar(group_shap_df, out_path):
    imp = group_shap_df.abs().mean(axis=0).sort_values(ascending=True)

    colors = []
    for name in imp.index:
        if name in ["Age", "T", "N", "M", "Gleason"]:
            colors.append("#4C78A8")
        else:
            colors.append("#F58518")

    plt.figure(figsize=(8, 6))
    plt.barh(imp.index, imp.values, color=colors)
    plt.xlabel("Mean |SHAP value|")
    plt.title("Global attribute importance")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    return imp


def plot_group_beeswarm(group_shap_df, group_display_df, out_path):
    import shap

    base_value = 0.0
    expl = shap.Explanation(
        values=group_shap_df.values,
        base_values=np.full(len(group_shap_df), base_value),
        data=group_display_df[group_shap_df.columns].values,
        feature_names=list(group_shap_df.columns),
    )

    plt.figure()
    shap.plots.beeswarm(expl, max_display=len(group_shap_df.columns), show=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_waterfall(group_shap_df, group_display_df, base_value, row_idx, out_path, title=None):
    import shap

    expl = shap.Explanation(
        values=group_shap_df.iloc[row_idx].values,
        base_values=base_value,
        data=group_display_df.iloc[row_idx][group_shap_df.columns].values,
        feature_names=list(group_shap_df.columns),
    )

    plt.figure()
    shap.plots.waterfall(expl, max_display=len(group_shap_df.columns), show=False)
    if title is not None:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_dependence(group_display_df, group_shap_df, top_features, y_risk, out_dir):
    for feat in top_features:
        plt.figure(figsize=(5.5, 4.5))
        plt.scatter(
            group_display_df[feat].values,
            group_shap_df[feat].values,
            c=y_risk.values,
            alpha=0.8
        )
        plt.xlabel(feat)
        plt.ylabel(f"SHAP value for {feat}")
        plt.title(f"Dependence plot: {feat}")
        plt.colorbar(label="Bi-CrossSurv risk")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"dependence_{feat.replace('/', '_').replace(' ', '_')}.png"), dpi=300, bbox_inches="tight")
        plt.close()


# =========================================================
# 7. 主程序
# =========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clinical_path", type=str, required=True)
    parser.add_argument("--cell_feat_path", type=str, required=True)
    parser.add_argument("--oof_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--model_type", type=str, default="auto", choices=["auto", "xgb", "extra_trees"])
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--make_dependence", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    try:
        import shap
    except Exception as e:
        raise ImportError("请先安装 shap：pip install shap") from e

    df, clinical_cols, cell_cols, cell_groups = prepare_merged_dataframe(
        clinical_path=args.clinical_path,
        cell_feat_path=args.cell_feat_path,
        oof_path=args.oof_path
    )

    # 原始 surrogate 输入：5 个临床 + 全部 cell features
    feature_cols = clinical_cols + cell_cols
    X = df[feature_cols].copy()
    y = df["risk"].astype(float)

    # surrogate fidelity（CV）
    y_cv_pred, metrics = compute_cv_fidelity(
        X=X,
        y=y,
        model_type=args.model_type,
        n_splits=args.n_splits,
        random_state=args.random_state
    )

    # 拟合最终 surrogate
    surrogate, used_type = build_surrogate(model_type=args.model_type, random_state=args.random_state)
    surrogate.fit(X, y)
    y_fit = surrogate.predict(X)

    # 计算 SHAP
    import shap
    explainer = shap.TreeExplainer(surrogate)
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    expected_value = explainer.expected_value
    if isinstance(expected_value, (list, np.ndarray)):
        expected_value = float(np.array(expected_value).reshape(-1)[0])
    else:
        expected_value = float(expected_value)

    # group-level SHAP（11 attributes）
    group_shap_df, group_order = aggregate_shap_values(
        shap_values=shap_values,
        feature_names=feature_cols,
        clinical_cols=clinical_cols,
        cell_groups=cell_groups
    )

    group_display_df = make_group_display_values(
        df=df,
        clinical_cols=clinical_cols,
        cell_groups=cell_groups
    )

    # 输出表
    merged_save = df[["ID", "time", "status", "risk"] + feature_cols].copy()
    merged_save.to_csv(os.path.join(args.out_dir, "merged_data_for_surrogate_shap.csv"), index=False)

    pd.DataFrame([metrics]).to_csv(os.path.join(args.out_dir, "surrogate_fidelity_metrics.csv"), index=False)

    group_importance = group_shap_df.abs().mean(axis=0).sort_values(ascending=False)
    group_importance_df = pd.DataFrame({
        "attribute": group_importance.index,
        "mean_abs_shap": group_importance.values
    })
    group_importance_df.to_csv(os.path.join(args.out_dir, "group_shap_importance.csv"), index=False)

    # 图1：fidelity
    plot_fidelity_scatter(
        y_true=y.values,
        y_pred=y_cv_pred,
        metrics=metrics,
        out_path=os.path.join(args.out_dir, "surrogate_fidelity_scatter.png")
    )

    # 图2：beeswarm
    plot_group_beeswarm(
        group_shap_df=group_shap_df,
        group_display_df=group_display_df,
        out_path=os.path.join(args.out_dir, "group_shap_beeswarm.png")
    )

    # 图3：bar
    imp_sorted = plot_group_bar(
        group_shap_df=group_shap_df,
        out_path=os.path.join(args.out_dir, "group_shap_bar.png")
    )

    # 图4/5：waterfall（自动选 1 个高风险事件、1 个低风险删失）
    high_event_df = df[df["status"] == 1].sort_values("risk", ascending=False)
    low_censor_df = df[df["status"] == 0].sort_values("risk", ascending=True)

    selected_cases = []

    if len(high_event_df) > 0:
        idx_high = high_event_df.index[0]
    else:
        idx_high = df["risk"].idxmax()

    if len(low_censor_df) > 0:
        idx_low = low_censor_df.index[0]
    else:
        idx_low = df["risk"].idxmin()

    selected_cases.append({
        "case_type": "high_risk_event",
        "ID": df.loc[idx_high, "ID"],
        "time": df.loc[idx_high, "time"],
        "status": df.loc[idx_high, "status"],
        "risk": df.loc[idx_high, "risk"]
    })
    selected_cases.append({
        "case_type": "low_risk_censored",
        "ID": df.loc[idx_low, "ID"],
        "time": df.loc[idx_low, "time"],
        "status": df.loc[idx_low, "status"],
        "risk": df.loc[idx_low, "risk"]
    })

    pd.DataFrame(selected_cases).to_csv(
        os.path.join(args.out_dir, "selected_waterfall_cases.csv"),
        index=False
    )

    plot_waterfall(
        group_shap_df=group_shap_df,
        group_display_df=group_display_df,
        base_value=expected_value,
        row_idx=idx_high,
        out_path=os.path.join(args.out_dir, f"waterfall_high_risk_{df.loc[idx_high, 'ID']}.png"),
        title=f"High-risk case: {df.loc[idx_high, 'ID']}"
    )

    plot_waterfall(
        group_shap_df=group_shap_df,
        group_display_df=group_display_df,
        base_value=expected_value,
        row_idx=idx_low,
        out_path=os.path.join(args.out_dir, f"waterfall_low_risk_{df.loc[idx_low, 'ID']}.png"),
        title=f"Low-risk case: {df.loc[idx_low, 'ID']}"
    )

    # 可选：dependence plots（取前 4 个）
    if args.make_dependence:
        top4 = list(imp_sorted.index[:4])
        plot_dependence(
            group_display_df=group_display_df,
            group_shap_df=group_shap_df,
            top_features=top4,
            y_risk=y,
            out_dir=args.out_dir
        )

    # 保存 metadata
    meta = {
        "surrogate_type": used_type,
        "n_samples": int(len(df)),
        "n_clinical_features": int(len(clinical_cols)),
        "n_cell_features": int(len(cell_cols)),
        "n_group_attributes": int(len(group_order)),
        "clinical_attributes": clinical_cols,
        "cell_groups": {k: len(v) for k, v in cell_groups.items()},
        "expected_value": expected_value,
    }
    with open(os.path.join(args.out_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("=" * 100)
    print(f"Surrogate model type: {used_type}")
    print(f"N samples: {len(df)}")
    print("Fidelity metrics:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.6f}")
        else:
            print(f"  {k}: {v}")
    print("=" * 100)
    print(f"Saved all outputs to: {args.out_dir}")


if __name__ == "__main__":
    main()