"""
Generate publication-quality vector PDF figures for the BiLSTM Fake News Detection report.
All figures are saved to ./figures/*.pdf.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import average_precision_score

# Clean academic styling (vector PDF friendly, TrueType font embedding)
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

PALETTE = ["#2B5C8F", "#D95F02", "#1B9E77", "#7570B3", "#E7298A", "#66A61E"]


def load_exp(results_dir: Path, name: str):
    with open(results_dir / name / "summary.json", "r", encoding="utf-8") as fp:
        summary = json.load(fp)
    preds = np.load(results_dir / name / "test_predictions.npz")
    return summary, preds


def fig1_data_exploration(results_dir: Path, fig_dir: Path):
    with open(results_dir / "eda_stats.json", "r", encoding="utf-8") as fp:
        eda = json.load(fp)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.1))

    # Panel (a): Label Distribution (Train vs Test)
    ax = axes[0]
    splits = ["Train\n(n=79,522)", "Test\n(n=7,011)"]
    fake_pct = [
        eda["train"]["label_counts"]["0"] / eda["train"]["total"] * 100,
        eda["test"]["label_counts"]["0"] / eda["test"]["total"] * 100,
    ]
    real_pct = [
        eda["train"]["label_counts"]["1"] / eda["train"]["total"] * 100,
        eda["test"]["label_counts"]["1"] / eda["test"]["total"] * 100,
    ]
    x = np.arange(len(splits))
    w = 0.34
    b1 = ax.bar(x - w / 2, fake_pct, width=w, label="Fake (Label=0)", color="#D95F02", edgecolor="white")
    b2 = ax.bar(x + w / 2, real_pct, width=w, label="Real (Label=1)", color="#2B5C8F", edgecolor="white")
    for bar, cnt in zip(b1, [eda["train"]["label_counts"]["0"], eda["test"]["label_counts"]["0"]]):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%\n({cnt:,})", ha="center", va="bottom", fontsize=8)
    for bar, cnt in zip(b2, [eda["train"]["label_counts"]["1"], eda["test"]["label_counts"]["1"]]):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%\n({cnt:,})", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylim(0, 84)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(a) Class Distribution Shift")
    ax.legend(frameon=False, loc="upper left")

    # Panel (b): Article Word Length Distribution
    ax = axes[1]
    tr_lens = np.clip(np.array(eda["train"]["word_lens_sample"]), 0, 2000)
    te_lens = np.clip(np.array(eda["test"]["word_lens_sample"]), 0, 2000)
    bins = np.linspace(0, 2000, 45)
    ax.hist(tr_lens, bins=bins, density=True, alpha=0.45, color="#2B5C8F", label=f"Train (med={eda['train']['word_len_quantiles']['p50']})")
    ax.hist(te_lens, bins=bins, density=True, alpha=0.45, color="#D95F02", label=f"Test (med={eda['test']['word_len_quantiles']['p50']})")
    ax.axvline(300, color="#1B9E77", linestyle="--", linewidth=1.6, label="max_len=300")
    ax.axvline(500, color="#7570B3", linestyle="-.", linewidth=1.6, label="max_len=500")
    ax.set_xlabel("Article Word Count (clipped at 2,000)")
    ax.set_ylabel("Density")
    ax.set_title("(b) Article Length Distribution")
    ax.legend(frameon=False, loc="upper right", fontsize=8)

    # Panel (c): Spurious Mojibake Encoding Artifact Rate
    ax = axes[2]
    m_fake = [eda["train"]["mojibake_rates"]["0"] * 100, eda["test"]["mojibake_rates"]["0"] * 100]
    m_real = [eda["train"]["mojibake_rates"]["1"] * 100, eda["test"]["mojibake_rates"]["1"] * 100]
    b1 = ax.bar(x - w / 2, m_fake, width=w, label="Fake (Label=0)", color="#D95F02", edgecolor="white")
    b2 = ax.bar(x + w / 2, m_real, width=w, label="Real (Label=1)", color="#2B5C8F", edgecolor="white")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Train", "Test"])
    ax.set_ylim(0, 114)
    ax.set_ylabel("Articles Containing Mojibake (%)")
    ax.set_title("(c) Spurious Encoding Artifact Rate")
    ax.legend(frameon=False, loc="upper left")

    plt.tight_layout()
    out = fig_dir / "fig1_data_exploration.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def fig2_cleaning_ablation(results_dir: Path, fig_dir: Path):
    exps = [
        ("exp1_clean_raw", "Raw\n(No Clean)"),
        ("exp2_clean_fix_basic", "Fix + Light\n(Keep Punct)"),
        ("exp3_clean_alpha", "Alpha Clean\n(No Punct)"),
        ("exp4_clean_paper_heavy", "Paper Heavy\n(Stop+Stem)"),
    ]
    val_f1, test_acc, test_f1, test_auc = [], [], [], []
    labels = []
    for key, label in exps:
        s, _ = load_exp(results_dir, key)
        labels.append(label)
        val_f1.append(s["val_metrics"]["macro_f1"] * 100)
        test_acc.append(s["test_metrics"]["acc"] * 100)
        test_f1.append(s["test_metrics"]["macro_f1"] * 100)
        test_auc.append(s["test_metrics"]["roc_auc"] * 100)

    x = np.arange(len(labels))
    w = 0.20
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    bars = [
        ax.bar(x - 1.5 * w, val_f1, width=w, label="Val Macro-F1", color="#7F9DB9"),
        ax.bar(x - 0.5 * w, test_acc, width=w, label="Test Accuracy", color="#2B5C8F"),
        ax.bar(x + 0.5 * w, test_f1, width=w, label="Test Macro-F1", color="#D95F02"),
        ax.bar(x + 1.5 * w, test_auc, width=w, label="Test ROC-AUC", color="#1B9E77"),
    ]
    for grp in bars:
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6, rotation=0)

    ymin = max(0, min(val_f1 + test_acc + test_f1 + test_auc) - 8)
    ax.set_ylim(ymin, 103.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score (%)")
    ax.set_title("Effect of Data Cleaning Strategies on BiLSTM Performance (max_len=300)")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15))

    plt.tight_layout()
    out = fig_dir / "fig2_cleaning_ablation.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def fig3_seq_arch_scale_ablation(results_dir: Path, fig_dir: Path, base_clean_exp: str):
    # Panel (a): Sequence length & truncation strategy
    seq_exps = [
        ("exp9_len150_head", "L=150\n(Head)"),
        (base_clean_exp, "L=300\n(Head)"),
        ("exp10_len500_head", "L=500\n(Head)"),
        ("exp7_len500_headtail", "L=500\n(Head+Tail)"),
    ]
    seq_exps = [(k, lbl) for k, lbl in seq_exps if (results_dir / k / "summary.json").exists()]

    # Panel (b): Architecture & training scale
    arch_exps = [
        ("exp5_arch_last_baseline", "BiLSTM-Last\n(Author Base)"),
        (base_clean_exp, "BiLSTM-Pool\n(Mean+Max)"),
        ("exp6_arch_attn", "BiLSTM-Attn\n(Attention)"),
        ("exp8_sample5k", "BiLSTM-Pool\n(5k Sample)"),
    ]
    arch_exps = [(k, lbl) for k, lbl in arch_exps if (results_dir / k / "summary.json").exists()]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.4))
    w = 0.34

    for ax, group, title in [
        (axes[0], seq_exps, "(a) Sequence Length & Truncation Strategy"),
        (axes[1], arch_exps, "(b) BiLSTM Architecture & Training Data Scale"),
    ]:
        labels = [lbl for _, lbl in group]
        accs, f1s = [], []
        for k, _ in group:
            s, _ = load_exp(results_dir, k)
            accs.append(s["test_metrics"]["acc"] * 100)
            f1s.append(s["test_metrics"]["macro_f1"] * 100)
        x = np.arange(len(labels))
        b1 = ax.bar(x - w / 2, accs, width=w, label="Test Accuracy", color="#2B5C8F")
        b2 = ax.bar(x + w / 2, f1s, width=w, label="Test Macro-F1", color="#D95F02")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.45, f"{h:.2f}", ha="center", va="bottom", fontsize=8.2)
        ymin = max(0, min(accs + f1s) - 6)
        ymax = min(100, max(accs + f1s) + 5.5)
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Score (%)")
        ax.set_title(title)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.01), fontsize=9.5)
    plt.tight_layout()
    out = fig_dir / "fig3_seq_arch_scale_ablation.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def fig4_training_curves(results_dir: Path, fig_dir: Path):
    exps = [
        ("exp1_clean_raw", "Raw (No Clean)", "#7570B3"),
        ("exp2_clean_fix_basic", "Fix + Light", "#2B5C8F"),
        ("exp3_clean_alpha", "Alpha Clean", "#1B9E77"),
        ("exp4_clean_paper_heavy", "Paper Heavy", "#D95F02"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 3.9))

    for key, label, color in exps:
        s, _ = load_exp(results_dir, key)
        hist = s["history"]
        epochs = [h["epoch"] for h in hist]
        tr_loss = [h["train_loss"] for h in hist]
        val_loss = [h["val_loss"] for h in hist]
        val_f1 = [h["val_macro_f1"] * 100 for h in hist]

        axes[0].plot(epochs, tr_loss, marker="o", markersize=4, linewidth=1.8, color=color, label=label)
        axes[1].plot(epochs, val_loss, marker="o", markersize=4, linewidth=1.8, color=color, label=label)
        axes[2].plot(epochs, val_f1, marker="o", markersize=4, linewidth=1.8, color=color, label=label)

    axes[0].set_title("(a) Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")

    axes[1].set_title("(b) Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("BCE Loss")

    axes[2].set_title("(c) Validation Macro-F1")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro-F1 (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False)
    plt.tight_layout()
    out = fig_dir / "fig4_training_curves.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def fig5_confusion_matrices(results_dir: Path, fig_dir: Path, best_clean_exp: str):
    pretty_names = {
        "exp1_clean_raw": "Exp1: Raw (Artifact Shortcut)",
        "exp3_clean_alpha": "Exp3: Alpha Clean (L=300)",
        "exp4_clean_paper_heavy": "Exp4: Paper Heavy (Stop+Stem)",
        "exp5_arch_last_baseline": "Exp5: Author BiLSTM-Last",
        "exp6_arch_attn": "Exp6: BiLSTM-Attn (L=300)",
        "exp7_len500_headtail": "Exp7: Best Clean (L=500 H+T)",
        "exp10_len500_head": "Exp10: Alpha Clean (L=500 Head)",
    }
    panels = [
        ("exp1_clean_raw", pretty_names["exp1_clean_raw"]),
        ("exp5_arch_last_baseline", pretty_names["exp5_arch_last_baseline"]),
        ("exp3_clean_alpha", pretty_names["exp3_clean_alpha"]),
        (best_clean_exp, pretty_names.get(best_clean_exp, f"Best Clean ({best_clean_exp})")),
    ]
    seen = set()
    uniq_panels = []
    for k, t in panels:
        if k not in seen and (results_dir / k / "summary.json").exists():
            seen.add(k)
            uniq_panels.append((k, t))

    n = len(uniq_panels)
    fig, axes = plt.subplots(1, n, figsize=(4.1 * n, 3.8))
    if n == 1:
        axes = [axes]

    for ax, (key, title) in zip(axes, uniq_panels):
        s, _ = load_exp(results_dir, key)
        cm = np.array(s["test_metrics"]["cm"], dtype=np.int64)
        cm_norm = cm / cm.sum(axis=1, keepdims=True) * 100.0
        annot = np.array([
            [f"{cm[i, j]:,}\n({cm_norm[i, j]:.1f}%)" for j in range(2)]
            for i in range(2)
        ])
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            cbar=False,
            square=True,
            linewidths=0.8,
            linecolor="white",
            xticklabels=["Pred Fake (0)", "Pred Real (1)"],
            yticklabels=["True Fake (0)", "True Real (1)"],
            ax=ax,
            annot_kws={"size": 9.5, "weight": "bold"},
        )
        acc = s["test_metrics"]["acc"] * 100
        f1 = s["test_metrics"]["macro_f1"] * 100
        ax.set_title(f"{title}\nAcc={acc:.2f}% | Macro-F1={f1:.2f}%", fontsize=9.8)
        ax.grid(False)

    plt.tight_layout()
    out = fig_dir / "fig5_confusion_matrices.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def fig6_roc_pr_curves(results_dir: Path, fig_dir: Path, best_clean_exp: str):
    pretty_names = {
        "exp1_clean_raw": "Exp1: Raw (No Clean)",
        "exp2_clean_fix_basic": "Exp2: Fix + Light",
        "exp3_clean_alpha": "Exp3: Alpha Clean (L=300)",
        "exp4_clean_paper_heavy": "Exp4: Paper Heavy",
        "exp5_arch_last_baseline": "Exp5: Author BiLSTM-Last",
        "exp6_arch_attn": "Exp6: BiLSTM-Attn (L=300)",
        "exp7_len500_headtail": "Exp7: Alpha + Pool (L=500 H+T)",
        "exp8_sample5k": "Exp8: 5k Stratified Sample",
    }
    candidates = [
        ("exp1_clean_raw", pretty_names["exp1_clean_raw"]),
        (best_clean_exp, pretty_names.get(best_clean_exp, best_clean_exp)),
        ("exp6_arch_attn", pretty_names["exp6_arch_attn"]),
        ("exp3_clean_alpha", pretty_names["exp3_clean_alpha"]),
        ("exp2_clean_fix_basic", pretty_names["exp2_clean_fix_basic"]),
        ("exp5_arch_last_baseline", pretty_names["exp5_arch_last_baseline"]),
        ("exp8_sample5k", pretty_names["exp8_sample5k"]),
    ]
    seen = set()
    exps = []
    for k, lbl in candidates:
        if k not in seen and (results_dir / k / "summary.json").exists():
            seen.add(k)
            exps.append((k, lbl))

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9))
    colors = ["#7570B3", "#1B9E77", "#E7298A", "#2B5C8F", "#D95F02", "#A6761D", "#666666"]

    for idx, (key, label) in enumerate(exps):
        s, pred = load_exp(results_dir, key)
        color = colors[idx % len(colors)]
        ls = "--" if key in ("exp1_clean_raw", "exp8_sample5k") else "-"
        auc = s["test_metrics"]["roc_auc"]
        ap = float(average_precision_score(pred["labels"], pred["probs"]))

        axes[0].plot(pred["fpr"], pred["tpr"], color=color, linestyle=ls, linewidth=1.9, label=f"{label} (AUC={auc:.4f})")
        axes[1].plot(pred["rec"], pred["prec"], color=color, linestyle=ls, linewidth=1.9, label=f"{label} (AP={ap:.4f})")

    axes[0].plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1.1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("(a) Test Set ROC Curves")
    axes[0].legend(frameon=False, loc="lower right", fontsize=8.2)

    axes[1].set_xlabel("Recall (Real News)")
    axes[1].set_ylabel("Precision (Real News)")
    axes[1].set_title("(b) Test Set Precision-Recall Curves")
    axes[1].legend(frameon=False, loc="lower left", fontsize=8.2)

    plt.tight_layout()
    out = fig_dir / "fig6_roc_pr_curves.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def export_summary_csv(results_dir: Path):
    import pandas as pd
    rows = []
    paths = sorted(
        results_dir.glob("exp*/summary.json"),
        key=lambda p: int(p.parent.name.split("exp")[1].split("_")[0]),
    )
    for p in paths:
        s = json.loads(p.read_text(encoding="utf-8"))
        c, vm, tm = s["config"], s["val_metrics"], s["test_metrics"]
        cm = tm["cm"]
        rows.append({
            "exp_name": s["exp_name"],
            "clean_mode": c["clean_mode"],
            "arch": c["arch"],
            "num_layers": c["num_layers"],
            "dropout": c["dropout"],
            "max_len": c["max_len"],
            "truncation": c["truncation"],
            "n_train_pool": s["n_train_pool"],
            "n_train": s["n_train"],
            "n_val": s["n_val"],
            "n_test": s["n_test"],
            "seed": c["seed"],
            "best_epoch": s["best_epoch"],
            "val_acc": round(vm["acc"], 4),
            "val_macro_f1": round(vm["macro_f1"], 4),
            "test_acc": round(tm["acc"], 4),
            "test_macro_f1": round(tm["macro_f1"], 4),
            "test_roc_auc": round(tm["roc_auc"], 4),
            "cm_tn": cm[0][0],
            "cm_fp": cm[0][1],
            "cm_fn": cm[1][0],
            "cm_tp": cm[1][1],
            "total_sec": s["total_sec"],
        })
    df = pd.DataFrame(rows)
    out = results_dir / "all_experiments_summary.csv"
    df.to_csv(out, index=False)
    print(f"Saved {out}")


def main():
    results_dir = Path("results")
    fig_dir = Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Identify best genuine clean experiment (excluding raw artifact runs)
    clean_candidates = [
        p.name for p in sorted(results_dir.iterdir())
        if p.is_dir() and (p / "summary.json").exists()
        and json.loads((p / "summary.json").read_text())["config"]["clean_mode"] != "raw"
    ]
    best_clean_exp = max(
        clean_candidates,
        key=lambda k: json.loads((results_dir / k / "summary.json").read_text())["test_metrics"]["macro_f1"],
    )
    print(f"Best non-raw experiment by Test Macro-F1: {best_clean_exp}")

    # Identify which Batch 1 clean mode was used as base for Batch 2
    base_clean_exp = "exp3_clean_alpha"
    if (results_dir / "exp5_arch_last_baseline" / "summary.json").exists():
        b2_mode = json.loads((results_dir / "exp5_arch_last_baseline" / "summary.json").read_text())["config"]["clean_mode"]
        mode_to_exp = {
            "fix_basic": "exp2_clean_fix_basic",
            "alpha_clean": "exp3_clean_alpha",
            "paper_heavy": "exp4_clean_paper_heavy",
        }
        base_clean_exp = mode_to_exp.get(b2_mode, "exp3_clean_alpha")

    export_summary_csv(results_dir)
    fig1_data_exploration(results_dir, fig_dir)
    fig2_cleaning_ablation(results_dir, fig_dir)
    fig3_seq_arch_scale_ablation(results_dir, fig_dir, base_clean_exp)
    fig4_training_curves(results_dir, fig_dir)
    fig5_confusion_matrices(results_dir, fig_dir, best_clean_exp)
    fig6_roc_pr_curves(results_dir, fig_dir, best_clean_exp)


if __name__ == "__main__":
    main()
