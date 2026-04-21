"""
results_analysis.py
-------------------
All data-loading and plotting logic for notebook 08.
Each public function takes the `data` dict returned by load_results().
"""
from __future__ import annotations
import glob, json, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from IPython.display import display

# ── Constants ─────────────────────────────────────────────────────────────────
VARIANT_LABELS = {
    "yolo_baseline": "Baseline", "yolo_cons_only": "Cons Only",
    "yolo_weight_only": "Weight Only", "yolo_full": "Full",
    "baseline": "Baseline", "cons_only": "Cons Only",
    "weight_only": "Weight Only", "full": "Full",
    "ruod_baseline": "Baseline", "ruod_cons_only": "Cons Only",
    "ruod_weight_only": "Weight Only", "ruod_full": "Full",
}
VARIANT_COLORS = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]
CORRUPTIONS    = ["attenuation", "haze", "turbidity", "blur"]
SEVERITIES     = [1, 2, 3, 4, 5]

plt.rcParams.update({
    "figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "font.size": 11,
})

def _grid(ax):
    ax.grid(True, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)


# ── Internal helpers ──────────────────────────────────────────────────────────
def _metrics(path: str) -> tuple[float, float]:
    with open(path) as f:
        d = json.load(f)
    return d["AP@[.5:.95]"], d.get("AP@0.5", float("nan"))


def _save(fig, save_dir: str | None, name: str):
    if save_dir:
        figs_dir = os.path.join(save_dir, "figs")
        os.makedirs(figs_dir, exist_ok=True)
        p = os.path.join(figs_dir, name)
        fig.savefig(p, bbox_inches="tight")
        print("Saved:", p)


def _label_bars(ax, bars, fmt="{:.3f}", offset=0.005):
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + offset,
                fmt.format(bar.get_height()),
                ha="center", va="bottom", fontsize=8.5)


# ── Data loading ──────────────────────────────────────────────────────────────
def load_results(results_dir: str) -> dict:
    """
    Load every result file from results_dir into a single dict.
    Pass this dict to every plot/table function.
    """
    r = results_dir

    # DETR baselines
    detr_base = {}
    for key in ["detr_duo_on_duo", "detr_duo_on_ruod",
                "detr_ruod_on_duo", "detr_ruod_on_ruod"]:
        m, a = _metrics(f"{r}/DETR_Baselines/{key}/metrics.json")
        detr_base[key] = {"mAP": m, "AP50": a}

    # DETR ablations (DUO→RUOD cross-domain)
    detr_abl = {}
    for v in ["baseline", "cons_only", "weight_only", "full"]:
        m, a = _metrics(f"{r}/DETR_Ablations/eval/duo_{v}/metrics.json")
        detr_abl[v] = {"mAP": m, "AP50": a}

    # DETR ablations (RUOD→DUO cross-domain)
    detr_abl_ruod = {}
    for v in ["ruod_baseline", "ruod_cons_only", "ruod_weight_only", "ruod_full"]:
        m, a = _metrics(f"{r}/DETR_Ablations_RUOD/{v}/metrics.json")
        detr_abl_ruod[v] = {"mAP": m, "AP50": a}

    # YOLO ablation CSVs
    def _yolo_csv(path):
        df = pd.read_csv(path)
        df["variant"] = df["variant"].map(VARIANT_LABELS)
        return df

    yolo_duo     = _yolo_csv(f"{r}/YOLO_Ablation_DUO/ablation_summary_fixed.csv")
    yolo_ruod    = _yolo_csv(f"{r}/YOLO_Ablation_RUOD/ablation_summary_fixed.csv")

    # Corruption robustness
    yolo_rob = pd.read_csv(f"{r}/YOLO_Corruptions/robustness_curves.csv")

    detr_rob_rows = []
    for corr in CORRUPTIONS:
        for s in SEVERITIES:
            p = f"{r}/DETR_Corruptions/eval/detr/{corr}_s{s}/metrics.json"
            if os.path.exists(p):
                m, a = _metrics(p)
                detr_rob_rows.append({"model": "detr", "corruption": corr,
                                       "severity": s, "mAP": m, "AP50": a})
    detr_rob = pd.DataFrame(detr_rob_rows)

    detr_ruod_rob_rows = []
    for corr in CORRUPTIONS:
        for s in SEVERITIES:
            p = f"{r}/DETR_Corruptions/eval/detr_ruod/{corr}_s{s}/metrics.json"
            if os.path.exists(p):
                m, a = _metrics(p)
                detr_ruod_rob_rows.append({"model": "detr_ruod", "corruption": corr,
                                            "severity": s, "mAP": m, "AP50": a})
    detr_ruod_rob = pd.DataFrame(detr_ruod_rob_rows)

    # YOLO training curves (results.csv per variant)
    training = {}
    for split, base in [("DUO",  f"{r}/YOLO_Ablation_DUO"),
                         ("RUOD", f"{r}/YOLO_Ablation_RUOD")]:
        training[split] = {}
        for vdir in sorted(glob.glob(f"{base}/yolo_*/")):
            csv = os.path.join(vdir, "results.csv")
            if not os.path.exists(csv):
                continue
            df = pd.read_csv(csv)
            df.columns = df.columns.str.strip()
            col = next((c for c in df.columns if "metrics/mAP50-95" in c), None)
            if col:
                vname = VARIANT_LABELS.get(os.path.basename(vdir.rstrip("/")), "")
                training[split][vname] = df[col].values

    DETR_CLEAN      = detr_base["detr_duo_on_duo"]["mAP"]
    DETR_RUOD_CLEAN = detr_base["detr_ruod_on_ruod"]["mAP"]
    YOLO_CLEAN      = yolo_duo[yolo_duo["variant"] == "Baseline"]["in_mAP"].values[0]

    return dict(res=r, detr_base=detr_base, detr_abl=detr_abl, detr_abl_ruod=detr_abl_ruod,
                yolo_duo=yolo_duo, yolo_ruod=yolo_ruod,
                yolo_rob=yolo_rob, detr_rob=detr_rob, detr_ruod_rob=detr_ruod_rob,
                training=training, DETR_CLEAN=DETR_CLEAN,
                DETR_RUOD_CLEAN=DETR_RUOD_CLEAN, YOLO_CLEAN=YOLO_CLEAN)


# ── Section 2: Baselines ──────────────────────────────────────────────────────
def table_baselines(data: dict):
    b, yd, yr = data["detr_base"], data["yolo_duo"], data["yolo_ruod"]
    by, byr = yd[yd.variant=="Baseline"].iloc[0], yr[yr.variant=="Baseline"].iloc[0]
    rows = [
        ("DETR","DUO","DUO",  b["detr_duo_on_duo"]["mAP"],  b["detr_duo_on_duo"]["AP50"]),
        ("DETR","DUO","RUOD", b["detr_duo_on_ruod"]["mAP"], b["detr_duo_on_ruod"]["AP50"]),
        ("DETR","RUOD","RUOD",b["detr_ruod_on_ruod"]["mAP"],b["detr_ruod_on_ruod"]["AP50"]),
        ("DETR","RUOD","DUO", b["detr_ruod_on_duo"]["mAP"], b["detr_ruod_on_duo"]["AP50"]),
        ("YOLO","DUO","DUO",  by["in_mAP"],  by["in_AP50"]),
        ("YOLO","DUO","RUOD", by["mAP"],     by["AP50"]),
        ("YOLO","RUOD","RUOD",byr["in_mAP"], byr["in_AP50"]),
        ("YOLO","RUOD","DUO", byr["mAP"],    byr["AP50"]),
    ]
    df = pd.DataFrame(rows, columns=["Model","Train","Test","mAP","AP50"])
    df["Type"] = df.apply(lambda r: "In-Domain" if r.Train == r.Test else "Cross-Domain", axis=1)
    df["Retention %"] = None
    for model in ["DETR","YOLO"]:
        for train in ["DUO","RUOD"]:
            mi = (df.Model==model)&(df.Train==train)&(df.Type=="In-Domain")
            mc = (df.Model==model)&(df.Train==train)&(df.Type=="Cross-Domain")
            if mi.any() and mc.any():
                df.loc[mc,"Retention %"] = round(
                    df.loc[mc,"mAP"].values[0] / df.loc[mi,"mAP"].values[0] * 100, 1)
    display(df[["Model","Train","Test","Type","mAP","AP50","Retention %"]]
            .style.format({"mAP":"{:.4f}","AP50":"{:.4f}"})
            .background_gradient(subset=["mAP","AP50"], cmap="YlGn")
            .set_caption("Table 1 — Baseline performance (all evaluation directions)"))
    return df


def plot_baselines(data: dict, save_dir: str | None = None):
    df = table_baselines(data)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, model in zip(axes, ["DETR","YOLO"]):
        sub = df[df.Model==model].copy()
        sub["label"] = sub.Train + "→" + sub.Test
        colors = ["#4C72B0" if t=="In-Domain" else "#C44E52" for t in sub.Type]
        bars = ax.bar(sub.label, sub.mAP, color=colors, edgecolor="white", width=0.55)
        _label_bars(ax, bars, "{:.3f}")
        ax.set_title(f"{model} — In-Domain vs Cross-Domain mAP", fontweight="bold")
        ax.set_ylabel("mAP@[.5:.95]"); ax.set_ylim(0, sub.mAP.max()*1.2)
        ax.tick_params(axis="x", rotation=20)
        ax.legend(handles=[mpatches.Patch(color="#4C72B0", label="In-Domain"),
                            mpatches.Patch(color="#C44E52", label="Cross-Domain")],
                  frameon=False)
        _grid(ax)
    plt.tight_layout()
    _save(fig, save_dir, "fig_baseline_comparison.png")
    plt.show()


# ── Section 3: YOLO ablations ─────────────────────────────────────────────────
def table_yolo_ablations(data: dict):
    def _tbl(df, caption):
        out = df[["variant","mAP","AP50","in_mAP","in_AP50","retention_pct","delta_mAP"]].copy()
        out.columns = ["Variant","Cross mAP","Cross AP50","In mAP","In AP50","Retention %","ΔmAP"]
        display(out.style
                .format({"Cross mAP":"{:.4f}","Cross AP50":"{:.4f}","In mAP":"{:.4f}",
                         "In AP50":"{:.4f}","Retention %":"{:.1f}","ΔmAP":"{:+.4f}"})
                .background_gradient(subset=["Cross mAP","Retention %"], cmap="YlGn")
                .set_caption(caption))

    _tbl(data["yolo_duo"],  "Table 2a — YOLO DUO→RUOD")
    _tbl(data["yolo_ruod"], "Table 2b — YOLO RUOD→DUO")


def plot_yolo_ablations(data: dict, save_dir: str | None = None):
    configs = [(data["yolo_duo"],  "DUO→RUOD"),
               (data["yolo_ruod"], "RUOD→DUO")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (df, title) in zip(axes, configs):
        x, w = np.arange(len(df)), 0.35
        b1 = ax.bar(x-w/2, df["mAP"],    width=w, color=VARIANT_COLORS,
                    edgecolor="white", alpha=0.9, label="Cross mAP")
        b2 = ax.bar(x+w/2, df["in_mAP"], width=w, color=VARIANT_COLORS,
                    edgecolor="white", alpha=0.45, hatch="//", label="In mAP")
        for bar in list(b1)+list(b2):
            _label_bars(ax, [bar], "{:.3f}", 0.004)
        ax.set_xticks(x); ax.set_xticklabels(df["variant"], rotation=15, fontsize=9)
        ax.set_title(title, fontweight="bold"); ax.set_ylabel("mAP@[.5:.95]")
        ax.set_ylim(0, max(df["in_mAP"].max(), df["mAP"].max())*1.2)
        ax.legend(frameon=False, fontsize=9)
        _grid(ax)
    plt.suptitle("YOLO Method Ablations — Cross vs In-Domain mAP", fontweight="bold", fontsize=13)
    plt.tight_layout()
    _save(fig, save_dir, "fig_yolo_ablations.png")
    plt.show()


# ── Section 4: DETR ablations ─────────────────────────────────────────────────
def _detr_abl_df(data: dict) -> pd.DataFrame:
    detr_in = data["detr_base"]["detr_duo_on_duo"]["mAP"]
    return pd.DataFrame([
        {"Variant": VARIANT_LABELS[v], "Cross mAP": d["mAP"], "Cross AP50": d["AP50"],
         "In mAP (ref)": detr_in,
         "Retention %": round(d["mAP"] / detr_in * 100, 1),
         "ΔmAP": round(d["mAP"] - data["detr_abl"]["baseline"]["mAP"], 4)}
        for v, d in data["detr_abl"].items()
    ])


def _detr_abl_ruod_df(data: dict) -> pd.DataFrame:
    ruod_in = data["detr_base"]["detr_ruod_on_ruod"]["mAP"]
    return pd.DataFrame([
        {"Variant": VARIANT_LABELS[v], "Cross mAP": d["mAP"], "Cross AP50": d["AP50"],
         "In mAP (ref)": ruod_in,
         "Retention %": round(d["mAP"] / ruod_in * 100, 1),
         "ΔmAP": round(d["mAP"] - data["detr_abl_ruod"]["ruod_baseline"]["mAP"], 4)}
        for v, d in data["detr_abl_ruod"].items()
    ])


def _unified_df(data: dict) -> pd.DataFrame:
    rows = []
    for _, r in _detr_abl_df(data).iterrows():
        rows.append({"Model": "DETR", "Direction": "DUO→RUOD", "Variant": r["Variant"],
                     "Cross mAP": r["Cross mAP"], "Cross AP50": r["Cross AP50"],
                     "Retention %": r["Retention %"], "ΔmAP": r["ΔmAP"]})
    for _, r in _detr_abl_ruod_df(data).iterrows():
        rows.append({"Model": "DETR", "Direction": "RUOD→DUO", "Variant": r["Variant"],
                     "Cross mAP": r["Cross mAP"], "Cross AP50": r["Cross AP50"],
                     "Retention %": r["Retention %"], "ΔmAP": r["ΔmAP"]})
    for df, direction in [(data["yolo_duo"], "DUO→RUOD"), (data["yolo_ruod"], "RUOD→DUO")]:
        for _, r in df.iterrows():
            rows.append({"Model": "YOLO", "Direction": direction, "Variant": r["variant"],
                         "Cross mAP": r["mAP"], "Cross AP50": r["AP50"],
                         "Retention %": r["retention_pct"], "ΔmAP": r["delta_mAP"]})
    return pd.DataFrame(rows)


def table_detr_ablations(data: dict):
    fmt = {"Cross mAP":"{:.4f}","Cross AP50":"{:.4f}",
           "In mAP (ref)":"{:.4f}","Retention %":"{:.1f}","ΔmAP":"{:+.4f}"}
    df_duo  = _detr_abl_df(data)
    df_ruod = _detr_abl_ruod_df(data)
    display(df_duo.style.format(fmt)
            .background_gradient(subset=["Cross mAP","Retention %"], cmap="YlGn")
            .set_caption("Table 3a — DETR ablations DUO→RUOD  |  In-domain ref = DUO→DUO"))
    display(df_ruod.style.format(fmt)
            .background_gradient(subset=["Cross mAP","Retention %"], cmap="YlGn")
            .set_caption("Table 3b — DETR ablations RUOD→DUO  |  In-domain ref = RUOD→RUOD"))
    return df_duo


def plot_detr_ablations(data: dict, save_dir: str | None = None):
    duo_df  = table_detr_ablations(data)
    ruod_df = _detr_abl_ruod_df(data)

    # Normalise both to the same column names as YOLO DataFrames
    def _norm(df):
        return pd.DataFrame({
            "variant": df["Variant"],
            "mAP":     df["Cross mAP"],
            "in_mAP":  df["In mAP (ref)"],
        })

    configs = [(_norm(duo_df), "DUO→RUOD"), (_norm(ruod_df), "RUOD→DUO")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (dfi, title) in zip(axes, configs):
        x, w = np.arange(len(dfi)), 0.35
        b1 = ax.bar(x - w/2, dfi["mAP"],    width=w, color=VARIANT_COLORS,
                    edgecolor="white", alpha=0.9, label="Cross mAP")
        b2 = ax.bar(x + w/2, dfi["in_mAP"], width=w, color=VARIANT_COLORS,
                    edgecolor="white", alpha=0.45, hatch="//", label="In mAP")
        for bar in list(b1) + list(b2):
            _label_bars(ax, [bar], "{:.3f}", 0.004)
        ax.set_xticks(x)
        ax.set_xticklabels(dfi["variant"], rotation=15, fontsize=9)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("mAP@[.5:.95]")
        ax.set_ylim(0, max(dfi["in_mAP"].max(), dfi["mAP"].max()) * 1.2)
        ax.legend(frameon=False, fontsize=9)
        _grid(ax)

    plt.suptitle("DETR Method Ablations — Cross vs In-Domain mAP", fontweight="bold", fontsize=13)
    plt.tight_layout()
    _save(fig, save_dir, "fig_detr_ablations.png")
    plt.show()


# ── Section 5: Unified summary ────────────────────────────────────────────────
def table_unified(data: dict):
    df = _unified_df(data)
    display(df.style
            .format({"Cross mAP":"{:.4f}","Cross AP50":"{:.4f}",
                     "Retention %":"{:.1f}","ΔmAP":"{:+.4f}"})
            .background_gradient(subset=["Cross mAP","Retention %"], cmap="YlGn")
            .set_caption("Table 4 — Unified ablation summary (both models, both directions)"))


# ── Section 6: Retention scatter ──────────────────────────────────────────────
def plot_retention_scatter(data: dict, save_dir: str | None = None):
    df = _unified_df(data)
    fig, ax = plt.subplots(figsize=(9, 5.5))

    # color = direction, shape = model
    model_markers = {"DETR": "o", "YOLO": "s"}
    dir_colors    = {"DUO→RUOD": "#4C72B0", "RUOD→DUO": "#C44E52"}
    variant_order = ["Baseline", "Cons Only", "Weight Only", "Full"]
    # number offsets (right, top, left, bottom) to stagger labels outside each marker
    num_offsets   = [(10, 0), (0, 9), (-10, 0), (0, -11)]

    for _, row in df.iterrows():
        c = dir_colors[row["Direction"]]
        m = model_markers[row["Model"]]
        vi = variant_order.index(row["Variant"]) if row["Variant"] in variant_order else 0
        dx, dy = num_offsets[vi]
        ax.scatter(row["Cross mAP"], row["Retention %"], color=c, marker=m,
                   s=120, zorder=5, edgecolors="white", linewidths=0.6)
        ax.annotate(str(vi + 1),
                    (row["Cross mAP"], row["Retention %"]),
                    textcoords="offset points", xytext=(dx, dy),
                    fontsize=8, color=c, fontweight="bold", ha="center", va="center")

    # legend — direction: colored squares (patches), model: marker shapes, variant: numbered key
    handles = []
    for label, color in dir_colors.items():
        handles.append(mpatches.Patch(color=color, label=f"Direction: {label}"))
    for label, marker in model_markers.items():
        handles.append(plt.scatter([], [], color="grey", marker=marker, s=80, label=f"Model: {label}"))
    handles.append(mpatches.Patch(color="none", label="1=Baseline  2=Cons Only\n3=Weight Only  4=Full"))
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left")

    _grid(ax)
    ax.set_xlabel("Cross-Domain mAP@[.5:.95]")
    ax.set_ylabel("Retention %  (cross / in-domain × 100)")
    ax.set_title("Cross-Domain mAP vs Retention Rate", fontweight="bold")
    plt.tight_layout()
    _save(fig, save_dir, "fig_retention_scatter.png")
    plt.show()


# ── Section 7: Corruption robustness ─────────────────────────────────────────
def plot_corruption_curves(data: dict, save_dir: str | None = None):
    yr, dr, drr = data["yolo_rob"], data["detr_rob"], data["detr_ruod_rob"]
    yc, dc, drc = data["YOLO_CLEAN"], data["DETR_CLEAN"], data["DETR_RUOD_CLEAN"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, corr in zip(axes.flatten(), CORRUPTIONS):
        ys  = yr[yr.corruption==corr].sort_values("severity")
        ds  = dr[dr.corruption==corr].sort_values("severity")
        drs = drr[drr.corruption==corr].sort_values("severity")
        ax.plot(ys.severity,  ys.mAP,  "o-",  color="#C44E52", lw=2, label="YOLO (DUO)")
        ax.plot(ds.severity,  ds.mAP,  "s--", color="#4C72B0", lw=2, label="DETR (DUO)")
        ax.plot(drs.severity, drs.mAP, "^:", color="#2CA02C",  lw=2, label="DETR (RUOD)")
        ax.axhline(yc,  color="#C44E52", ls=":", alpha=0.4, lw=1.2)
        ax.axhline(dc,  color="#4C72B0", ls=":", alpha=0.4, lw=1.2)
        ax.axhline(drc, color="#2CA02C", ls=":", alpha=0.4, lw=1.2)
        ax.set_title(corr.capitalize(), fontweight="bold")
        ax.set_xlabel("Severity"); ax.set_ylabel("mAP@[.5:.95]")
        ax.set_xticks(SEVERITIES); ax.set_ylim(0, max(yc, dc, drc)*1.15)
        ax.legend(frameon=False, fontsize=8.5)
        _grid(ax)
    plt.suptitle("Corruption Robustness — mAP vs Severity", fontweight="bold", fontsize=13)
    plt.tight_layout()
    _save(fig, save_dir, "fig_corruption_curves.png")
    plt.show()


def plot_corruption_relative(data: dict, save_dir: str | None = None):
    yr, dr, drr = data["yolo_rob"], data["detr_rob"], data["detr_ruod_rob"]
    yc, dc, drc = data["YOLO_CLEAN"], data["DETR_CLEAN"], data["DETR_RUOD_CLEAN"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
    for ax, corr in zip(axes.flatten(), CORRUPTIONS):
        ys  = yr[yr.corruption==corr].sort_values("severity")
        ds  = dr[dr.corruption==corr].sort_values("severity")
        drs = drr[drr.corruption==corr].sort_values("severity")
        ax.plot(ys.severity,  ys.mAP/yc*100,  "o-",  color="#C44E52", lw=2, label="YOLO (DUO)")
        ax.plot(ds.severity,  ds.mAP/dc*100,  "s--", color="#4C72B0", lw=2, label="DETR (DUO)")
        ax.plot(drs.severity, drs.mAP/drc*100, "^:", color="#2CA02C",  lw=2, label="DETR (RUOD)")
        ax.axhline(100, color="grey", ls=":", alpha=0.5)
        ax.set_title(corr.capitalize(), fontweight="bold")
        ax.set_xlabel("Severity"); ax.set_ylabel("% of clean mAP retained")
        ax.set_xticks(SEVERITIES); ax.set_ylim(0, 120)
        ax.legend(frameon=False, fontsize=8.5)
        _grid(ax)
    plt.suptitle("Relative Robustness — % Clean mAP Retained", fontweight="bold", fontsize=13)
    plt.tight_layout()
    _save(fig, save_dir, "fig_corruption_relative.png")
    plt.show()


def plot_corruption_heatmap(data: dict, save_dir: str | None = None):
    fig, axes = plt.subplots(1, 3, figsize=(20, 4))
    for ax, (rob, model, clean) in zip(axes, [
        (data["detr_rob"],     "DETR (DUO)",  data["DETR_CLEAN"]),
        (data["detr_ruod_rob"],"DETR (RUOD)", data["DETR_RUOD_CLEAN"]),
        (data["yolo_rob"],     "YOLO (DUO)",  data["YOLO_CLEAN"]),
    ]):
        pivot = rob.pivot(index="corruption", columns="severity", values="mAP")
        pivot.index = [c.capitalize() for c in pivot.index]
        sns.heatmap(pivot, ax=ax, annot=True, fmt=".3f", cmap="YlOrRd_r",
                    cbar_kws={"label": "mAP"}, linewidths=0.5)
        ax.grid(False)
        ax.set_title(f"{model} — mAP heatmap  (clean={clean:.3f})", fontweight="bold")
        ax.set_xlabel("Severity"); ax.set_ylabel("")
    plt.tight_layout()
    _save(fig, save_dir, "fig_corruption_heatmap.png")
    plt.show()


# ── Section 8: Training curves ────────────────────────────────────────────────
def plot_training_curves(data: dict, save_dir: str | None = None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, split in zip(axes, ["DUO", "RUOD"]):
        curves = data["training"].get(split, {})
        for i, (label, vals) in enumerate(sorted(curves.items())):
            ax.plot(vals, lw=2, label=label, color=VARIANT_COLORS[i % len(VARIANT_COLORS)])
        ax.set_title(f"YOLO Training — {split} (with enhanced)", fontweight="bold")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Val mAP@[.5:.95]")
        ax.legend(frameon=False)
        _grid(ax)
    plt.tight_layout()
    _save(fig, save_dir, "fig_yolo_training_curves.png")
    plt.show()


# ── Section 9: Key findings ───────────────────────────────────────────────────
def print_key_findings(data: dict):
    da, db = data["detr_abl"], data["detr_base"]
    yd, yruod = data["yolo_duo"], data["yolo_ruod"]
    yr, dr, drr = data["yolo_rob"], data["detr_rob"], data["detr_ruod_rob"]
    yc, dc, drc = data["YOLO_CLEAN"], data["DETR_CLEAN"], data["DETR_RUOD_CLEAN"]

    print("=" * 65)
    print("  KEY FINDINGS")
    print("=" * 65)

    best_detr = max(da.items(), key=lambda x: x[1]["mAP"])
    base_cross = da["baseline"]["mAP"]
    print(f"\nDETR (DUO→RUOD):")
    print(f"  Baseline cross mAP : {base_cross:.4f}")
    print(f"  Best variant       : {VARIANT_LABELS[best_detr[0]]}  ({best_detr[1]['mAP']:.4f})")
    print(f"  Gain               : {best_detr[1]['mAP']-base_cross:+.4f}")
    print(f"  Retention (base)   : {base_cross/dc*100:.1f}%")

    da_ruod = data["detr_abl_ruod"]
    best_detr_ruod = max(da_ruod.items(), key=lambda x: x[1]["mAP"])
    base_cross_ruod = da_ruod["ruod_baseline"]["mAP"]
    print(f"\nDETR (RUOD→DUO):")
    print(f"  Baseline cross mAP : {base_cross_ruod:.4f}")
    print(f"  Best variant       : {VARIANT_LABELS[best_detr_ruod[0]]}  ({best_detr_ruod[1]['mAP']:.4f})")
    print(f"  Gain               : {best_detr_ruod[1]['mAP']-base_cross_ruod:+.4f}")
    print(f"  In-domain (RUOD)   : {drc:.4f}")
    print(f"  Retention (base)   : {base_cross_ruod/drc*100:.1f}%")

    def _yolo_block(df, direction):
        base = df[df.variant == "Baseline"].iloc[0]
        best = df.loc[df["mAP"].idxmax()]
        print(f"\nYOLO {direction}:")
        print(f"  Baseline cross mAP : {base['mAP']:.4f}")
        print(f"  Baseline in-domain : {base['in_mAP']:.4f}")
        print(f"  Retention (base)   : {base['retention_pct']:.1f}%")
        print(f"  Best variant       : {best['variant']}  ({best['mAP']:.4f})")
        print(f"  Gain               : {best['mAP']-base['mAP']:+.4f}")
        print(f"  Retention (best)   : {best['retention_pct']:.1f}%")

    _yolo_block(yd,    "DUO→RUOD")
    _yolo_block(yruod, "RUOD→DUO")

    print(f"\nCorruption Robustness at Severity 5 (% of clean mAP):")
    print(f"  {'Corruption':<14} {'DETR(DUO)':>10} {'DETR(RUOD)':>11} {'YOLO':>8}")
    for corr in CORRUPTIONS:
        d   = dr[(dr.corruption==corr)&(dr.severity==5)]["mAP"].values
        dru = drr[(drr.corruption==corr)&(drr.severity==5)]["mAP"].values
        y   = yr[(yr.corruption==corr)&(yr.severity==5)]["mAP"].values
        dp  = f"{d[0]/dc*100:.1f}%"   if len(d)   else "N/A"
        drp = f"{dru[0]/drc*100:.1f}%" if len(dru) else "N/A"
        yp  = f"{y[0]/yc*100:.1f}%"   if len(y)   else "N/A"
        print(f"  {corr.capitalize():<14} {dp:>10} {drp:>11} {yp:>8}")
    print()
