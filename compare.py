"""
compare.py
----------
Trains all six models, evaluates them, and saves 8 individual chart PNGs
to the ./charts/ directory plus a combined overview PNG.

Usage:
    python compare.py processed_data.csv

Output files (in ./charts/):
    01_metric_bar.png      Grouped bar — Accuracy / Precision / Recall / F1 / AUC-ROC
    02_cv_auc.png          5-Fold CV AUC with error bars
    03_roc_curves.png      ROC curves for all models
    04_pr_curves.png       Precision-Recall curves
    05_training_time.png   Training time comparison
    06_dnn_history.png     DNN loss + accuracy over epochs
    07_radar.png           Multi-metric spider chart
    08_heatmap.png         Metric heatmap
    00_combined.png        All 8 panels in a single figure (for the report)
"""

import os
import sys
import json
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

sys.path.insert(0, os.path.dirname(__file__))

from data_loader import load_dataset
from models import ALL_TRAINERS

CHARTS_DIR = os.path.join(os.path.dirname(__file__), 'charts')
os.makedirs(CHARTS_DIR, exist_ok=True)

# ── Visual style ──────────────────────────────────────────────────────────────

BG_DARK   = '#0F1117'
BG_PANEL  = '#1A1D27'
EDGE      = '#333344'
TICK_CLR  = '#AAAAAA'
LABEL_CLR = '#CCCCCC'

PALETTE = {
    'Logistic Regression': '#4C72B0',
    'SVM (RBF)':           '#DD8452',
    'Random Forest':       '#55A868',
    'XGBoost':             '#C44E52',
    'LightGBM':            '#8172B3',
    'DNN':                 '#937860',
}

TITLE_KW = dict(color='white', fontsize=11, fontweight='bold', pad=8)
LABEL_KW = dict(color=LABEL_CLR, fontsize=8)

DPI        = 150
SINGLE_SZ  = (7, 4.5)
COMBINED_W = 20
COMBINED_H = 24


def _style_ax(ax):
    ax.set_facecolor(BG_PANEL)
    ax.tick_params(colors=TICK_CLR, labelsize=7)
    for sp in ax.spines.values():
        sp.set_edgecolor(EDGE)
    ax.xaxis.label.set_color(LABEL_CLR)
    ax.yaxis.label.set_color(LABEL_CLR)


def _save(fig, name: str):
    path = os.path.join(CHARTS_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✓  {path}")
    return path


# =============================================================================
# Individual chart functions — each accepts results dict, draws, and returns fig
# =============================================================================

def chart_metric_bar(results: dict) -> plt.Figure:
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC-ROC']
    names   = list(results.keys())
    colors  = [PALETTE[n] for n in names]

    fig, ax = plt.subplots(figsize=SINGLE_SZ, facecolor=BG_DARK)
    _style_ax(ax)

    x   = np.arange(len(metrics))
    w   = 0.13
    off = np.linspace(-(len(names)-1)/2*w, (len(names)-1)/2*w, len(names))

    for i, name in enumerate(names):
        vals = [results[name]['metrics'][m] for m in metrics]
        ax.bar(x + off[i], vals, w, label=name, color=PALETTE[name], alpha=0.88, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, **LABEL_KW)
    ax.set_ylim(0.5, 1.05)
    ax.set_ylabel('Score', **LABEL_KW)
    ax.set_title('Metric comparison — all models', **TITLE_KW)
    ax.legend(loc='lower right', fontsize=7, facecolor=BG_PANEL,
              labelcolor='white', framealpha=0.6)
    ax.yaxis.grid(True, color=EDGE, linestyle='--', alpha=0.6, zorder=0)
    fig.tight_layout()
    return fig


def chart_cv_auc(results: dict) -> plt.Figure:
    names  = list(results.keys())
    means  = [results[n]['cv_score'][0] for n in names]
    stds   = [results[n]['cv_score'][1] for n in names]
    colors = [PALETTE[n] for n in names]

    fig, ax = plt.subplots(figsize=SINGLE_SZ, facecolor=BG_DARK)
    _style_ax(ax)

    y_pos = np.arange(len(names))
    ax.barh(y_pos, means, xerr=stds, color=colors, alpha=0.85,
            height=0.55, capsize=4, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, **LABEL_KW)
    ax.set_xlim(0.5, 1.05)
    ax.set_xlabel('CV AUC-ROC', **LABEL_KW)
    ax.set_title('5-Fold cross-validated AUC', **TITLE_KW)
    ax.xaxis.grid(True, color=EDGE, linestyle='--', alpha=0.6, zorder=0)

    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(m + s + 0.005, i, f'{m:.3f}', va='center',
                color='white', fontsize=8)
    fig.tight_layout()
    return fig


def chart_roc(results: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=SINGLE_SZ, facecolor=BG_DARK)
    _style_ax(ax)

    for name, res in results.items():
        fpr, tpr, auc_val = res['roc']
        lw = 2.5 if name == 'DNN' else 1.8
        ls = '--' if name == 'DNN' else '-'
        ax.plot(fpr, tpr, color=PALETTE[name], lw=lw, ls=ls,
                label=f'{name}  (AUC={auc_val:.3f})')

    ax.plot([0, 1], [0, 1], 'w:', lw=1, alpha=0.4)
    ax.set_xlabel('False Positive Rate', **LABEL_KW)
    ax.set_ylabel('True Positive Rate', **LABEL_KW)
    ax.set_title('ROC curves', **TITLE_KW)
    ax.legend(loc='lower right', fontsize=7.5, facecolor=BG_PANEL,
              labelcolor='white', framealpha=0.6)
    fig.tight_layout()
    return fig


def chart_pr(results: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=SINGLE_SZ, facecolor=BG_DARK)
    _style_ax(ax)

    for name, res in results.items():
        prec, rec = res['pr']
        ax.plot(rec, prec, color=PALETTE[name], lw=1.8, label=name)

    ax.set_xlabel('Recall', **LABEL_KW)
    ax.set_ylabel('Precision', **LABEL_KW)
    ax.set_title('Precision-Recall curves', **TITLE_KW)
    ax.legend(loc='lower left', fontsize=7, facecolor=BG_PANEL,
              labelcolor='white', framealpha=0.6)
    fig.tight_layout()
    return fig


def chart_train_time(results: dict) -> plt.Figure:
    names  = list(results.keys())
    times  = [results[n]['train_time'] for n in names]
    colors = [PALETTE[n] for n in names]

    fig, ax = plt.subplots(figsize=SINGLE_SZ, facecolor=BG_DARK)
    _style_ax(ax)

    bars = ax.barh(names, times, color=colors, alpha=0.85, height=0.55)
    ax.set_xlabel('Seconds', **LABEL_KW)
    ax.set_title('Training time', **TITLE_KW)
    ax.xaxis.grid(True, color=EDGE, linestyle='--', alpha=0.6)

    for bar, t in zip(bars, times):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f'{t:.2f}s', va='center', color='white', fontsize=8)
    fig.tight_layout()
    return fig


def chart_dnn_history(dnn_history) -> plt.Figure:
    fig, ax = plt.subplots(figsize=SINGLE_SZ, facecolor=BG_DARK)
    _style_ax(ax)

    eps = range(1, len(dnn_history.history['loss']) + 1)
    ax.plot(eps, dnn_history.history['loss'],     color='#4C72B0', lw=2,   label='Train loss')
    ax.plot(eps, dnn_history.history['val_loss'], color='#C44E52', lw=2,   label='Val loss', ls='--')

    ax2 = ax.twinx()
    ax2.plot(eps, dnn_history.history['accuracy'],     color='#55A868', lw=1.5, label='Train acc', ls=':')
    ax2.plot(eps, dnn_history.history['val_accuracy'], color='#DD8452', lw=1.5, label='Val acc',   ls='-.')
    ax2.set_ylabel('Accuracy', color=TICK_CLR, fontsize=8)
    ax2.tick_params(colors=TICK_CLR, labelsize=7)

    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labs1 + labs2, loc='upper right', fontsize=7,
              facecolor=BG_PANEL, labelcolor='white', framealpha=0.6)
    ax.set_xlabel('Epoch', **LABEL_KW)
    ax.set_ylabel('Loss',  **LABEL_KW)
    ax.set_title('DNN training history', **TITLE_KW)
    fig.tight_layout()
    return fig


def chart_radar(results: dict) -> plt.Figure:
    radar_metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC-ROC']
    N = len(radar_metrics)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5.5, 5.5), facecolor=BG_DARK,
                           subplot_kw=dict(polar=True))
    ax.set_facecolor(BG_PANEL)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_metrics, color=LABEL_CLR, fontsize=8)
    ax.set_ylim(0.5, 1.0)
    ax.tick_params(colors=TICK_CLR)
    ax.spines['polar'].set_color(EDGE)

    for name, res in results.items():
        vals = [res['metrics'][m] for m in radar_metrics] + [res['metrics'][radar_metrics[0]]]
        ax.plot(angles, vals, color=PALETTE[name], lw=2, label=name)
        ax.fill(angles, vals, color=PALETTE[name], alpha=0.07)

    ax.set_title('Radar — multi-metric view', color='white', fontsize=11,
                 fontweight='bold', pad=18)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=7,
              facecolor=BG_PANEL, labelcolor='white')
    fig.tight_layout()
    return fig


def chart_heatmap(results: dict) -> plt.Figure:
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC-ROC']
    names   = list(results.keys())

    import pandas as pd
    data = pd.DataFrame(
        {m: [results[n]['metrics'][m] for n in names] for m in metrics},
        index=names
    )

    fig, ax = plt.subplots(figsize=(6.5, 4), facecolor=BG_DARK)
    _style_ax(ax)

    sns.heatmap(data, ax=ax, annot=True, fmt='.3f', cmap='YlOrRd',
                linewidths=0.5, linecolor=EDGE,
                cbar_kws={'shrink': 0.7},
                annot_kws={'size': 8, 'color': 'black'})
    ax.set_title('Metric heatmap', **TITLE_KW)
    ax.tick_params(axis='x', rotation=30, labelsize=8)
    ax.tick_params(axis='y', rotation=0,  labelsize=8)
    fig.tight_layout()
    return fig


def chart_combined(results: dict, dnn_history) -> plt.Figure:
    """All 8 panels in a single figure."""
    fig = plt.figure(figsize=(COMBINED_W, COMBINED_H), facecolor=BG_DARK)
    gs  = gridspec.GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.35)

    panels = [
        (gs[0, :2], chart_metric_bar),
        (gs[0, 2],  chart_cv_auc),
        (gs[1, :2], chart_roc),
        (gs[1, 2],  chart_pr),
        (gs[2, 0],  chart_train_time),
        (gs[2, 1:], lambda r: chart_dnn_history(dnn_history)),
        (gs[3, :2], chart_radar),
        (gs[3, 2],  chart_heatmap),
    ]

    for spec, fn in panels:
        sub = fig.add_subplot(spec, polar=(fn == chart_radar))
        sfig = fn(results)
        # Copy axis contents into the subplot
        src_ax = sfig.axes[0]
        sub.set_facecolor(BG_PANEL)

    # Easier approach: just redraw each panel directly onto the combined figure axes
    _axes = [fig.add_subplot(s, polar=(i == 6)) for i, (s, _) in enumerate(panels)]

    for ax in _axes:
        ax.clear()
        ax.set_facecolor(BG_PANEL)
        ax.tick_params(colors=TICK_CLR, labelsize=7)
        for sp in ax.spines.values():
            sp.set_edgecolor(EDGE)

    metrics_list = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC-ROC']
    names        = list(results.keys())

    # (A) metric bar
    ax = _axes[0]
    x   = np.arange(len(metrics_list))
    w   = 0.13
    off = np.linspace(-(len(names)-1)/2*w, (len(names)-1)/2*w, len(names))
    for i, name in enumerate(names):
        vals = [results[name]['metrics'][m] for m in metrics_list]
        ax.bar(x + off[i], vals, w, label=name, color=PALETTE[name], alpha=0.88, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(metrics_list, fontsize=7, color=LABEL_CLR)
    ax.set_ylim(0.5, 1.05); ax.set_ylabel('Score', **LABEL_KW)
    ax.set_title('(A) Metric comparison', **TITLE_KW)
    ax.legend(loc='lower right', fontsize=6.5, facecolor=BG_PANEL, labelcolor='white', framealpha=0.6)
    ax.yaxis.grid(True, color=EDGE, linestyle='--', alpha=0.6, zorder=0)

    # (B) CV AUC
    ax = _axes[1]
    means = [results[n]['cv_score'][0] for n in names]
    stds  = [results[n]['cv_score'][1] for n in names]
    y_pos = np.arange(len(names))
    ax.barh(y_pos, means, xerr=stds, color=[PALETTE[n] for n in names],
            alpha=0.85, height=0.55, capsize=4, zorder=3)
    ax.set_yticks(y_pos); ax.set_yticklabels(names, fontsize=7, color=LABEL_CLR)
    ax.set_xlim(0.5, 1.05); ax.set_xlabel('CV AUC', **LABEL_KW)
    ax.set_title('(B) 5-Fold CV AUC', **TITLE_KW)
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(m + s + 0.003, i, f'{m:.3f}', va='center', color='white', fontsize=7)

    # (C) ROC
    ax = _axes[2]
    for name, res in results.items():
        fpr, tpr, auc_val = res['roc']
        ax.plot(fpr, tpr, color=PALETTE[name], lw=1.8,
                ls='--' if name == 'DNN' else '-',
                label=f'{name} ({auc_val:.3f})')
    ax.plot([0,1],[0,1],'w:',lw=1,alpha=0.4)
    ax.set_xlabel('FPR', **LABEL_KW); ax.set_ylabel('TPR', **LABEL_KW)
    ax.set_title('(C) ROC curves', **TITLE_KW)
    ax.legend(loc='lower right', fontsize=6.5, facecolor=BG_PANEL, labelcolor='white', framealpha=0.6)

    # (D) PR
    ax = _axes[3]
    for name, res in results.items():
        prec, rec = res['pr']
        ax.plot(rec, prec, color=PALETTE[name], lw=1.8, label=name)
    ax.set_xlabel('Recall', **LABEL_KW); ax.set_ylabel('Precision', **LABEL_KW)
    ax.set_title('(D) Precision-Recall', **TITLE_KW)
    ax.legend(loc='lower left', fontsize=6.5, facecolor=BG_PANEL, labelcolor='white', framealpha=0.6)

    # (E) Training time
    ax = _axes[4]
    times = [results[n]['train_time'] for n in names]
    bars  = ax.barh(names, times, color=[PALETTE[n] for n in names], alpha=0.85, height=0.55)
    ax.set_xlabel('Seconds', **LABEL_KW); ax.set_title('(E) Training time', **TITLE_KW)
    for bar, t in zip(bars, times):
        ax.text(bar.get_width()+0.02, bar.get_y()+bar.get_height()/2,
                f'{t:.2f}s', va='center', color='white', fontsize=7)

    # (F) DNN history
    ax = _axes[5]
    eps = range(1, len(dnn_history.history['loss']) + 1)
    ax.plot(eps, dnn_history.history['loss'],     color='#4C72B0', lw=2,   label='Train loss')
    ax.plot(eps, dnn_history.history['val_loss'], color='#C44E52', lw=2,   label='Val loss', ls='--')
    ax6b = ax.twinx()
    ax6b.plot(eps, dnn_history.history['accuracy'],     color='#55A868', lw=1.5, label='Train acc', ls=':')
    ax6b.plot(eps, dnn_history.history['val_accuracy'], color='#DD8452', lw=1.5, label='Val acc',   ls='-.')
    ax6b.tick_params(colors=TICK_CLR, labelsize=7)
    ax6b.set_ylabel('Accuracy', color=TICK_CLR, fontsize=7)
    l1,lb1 = ax.get_legend_handles_labels()
    l2,lb2 = ax6b.get_legend_handles_labels()
    ax.legend(l1+l2, lb1+lb2, loc='upper right', fontsize=6.5,
              facecolor=BG_PANEL, labelcolor='white', framealpha=0.6)
    ax.set_xlabel('Epoch', **LABEL_KW); ax.set_ylabel('Loss', **LABEL_KW)
    ax.set_title('(F) DNN training history', **TITLE_KW)

    # (G) Radar
    ax = _axes[6]
    radar_m = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC-ROC']
    N = len(radar_m)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist() + [0]
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_m, color=LABEL_CLR, fontsize=7)
    ax.set_ylim(0.5, 1.0)
    ax.tick_params(colors=TICK_CLR, labelsize=6)
    ax.spines['polar'].set_color(EDGE)
    for name, res in results.items():
        vals = [res['metrics'][m] for m in radar_m] + [res['metrics'][radar_m[0]]]
        ax.plot(angles, vals, color=PALETTE[name], lw=2, label=name)
        ax.fill(angles, vals, color=PALETTE[name], alpha=0.07)
    ax.set_title('(G) Radar', color='white', fontsize=11, fontweight='bold', pad=14)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=6.5,
              facecolor=BG_PANEL, labelcolor='white')

    # (H) Heatmap
    ax = _axes[7]
    import pandas as pd
    heat = pd.DataFrame(
        {m: [results[n]['metrics'][m] for n in names] for m in metrics_list},
        index=names
    )
    sns.heatmap(heat, ax=ax, annot=True, fmt='.3f', cmap='YlOrRd',
                linewidths=0.5, linecolor=EDGE,
                cbar_kws={'shrink': 0.7},
                annot_kws={'size': 7, 'color': 'black'})
    ax.set_title('(H) Heatmap', **TITLE_KW)
    ax.tick_params(axis='x', rotation=30, labelsize=7)
    ax.tick_params(axis='y', rotation=0,  labelsize=7)

    fig.suptitle('Heart Disease Prediction — Algorithm Benchmark',
                 color='white', fontsize=14, fontweight='bold', y=0.99)
    return fig


# =============================================================================
# Print summary table
# =============================================================================

def print_summary(results: dict) -> None:
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC-ROC']
    best_f1 = max(results, key=lambda n: results[n]['metrics']['F1'])

    print("\n" + "=" * 90)
    print(f"{'Model':<22} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} "
          f"{'AUC':>6} {'CV-AUC':>12} {'Time':>8}")
    print("-" * 90)
    for name, res in results.items():
        m = res['metrics']
        cv_mean, cv_std = res['cv_score']
        marker = " ◀ best F1" if name == best_f1 else ""
        print(f"{name:<22} {m['Accuracy']:>6.3f} {m['Precision']:>6.3f} "
              f"{m['Recall']:>6.3f} {m['F1']:>6.3f} {m['AUC-ROC']:>6.3f} "
              f"{cv_mean:>6.3f}±{cv_std:.3f} {res['train_time']:>6.2f}s{marker}")
    print("=" * 90)
    print(f"  Best F1 → {best_f1}")


# =============================================================================
# Main
# =============================================================================

def main(csv_path: str):
    print(f"\n{'='*60}")
    print("  Heart Disease — Full Algorithm Comparison")
    print(f"{'='*60}\n")

    splits, _ = load_dataset(csv_path)
    results   = {}
    dnn_history = None

    for trainer in ALL_TRAINERS:
        name = trainer.__module__.split('.')[-1].replace('_model', '').replace('_', ' ').title()
        print(f"[Training]  {name} ...", end=' ', flush=True)
        res = trainer(splits)
        results[res['name']] = res
        if 'history' in res:
            dnn_history = res['history']
        print(f"AUC={res['metrics']['AUC-ROC']:.3f}  F1={res['metrics']['F1']:.3f}  "
              f"time={res['train_time']:.2f}s")

    print_summary(results)

    # Save individual charts
    print(f"\n[Charts]  Saving to {CHARTS_DIR}/")
    _save(chart_metric_bar(results),          '01_metric_bar.png')
    _save(chart_cv_auc(results),              '02_cv_auc.png')
    _save(chart_roc(results),                 '03_roc_curves.png')
    _save(chart_pr(results),                  '04_pr_curves.png')
    _save(chart_train_time(results),          '05_training_time.png')
    _save(chart_dnn_history(dnn_history),     '06_dnn_history.png')
    _save(chart_radar(results),               '07_radar.png')
    _save(chart_heatmap(results),             '08_heatmap.png')
    _save(chart_combined(results, dnn_history), '00_combined.png')

    print("\n[Done]  Run generate_report.js to produce the Word report.")
    return results


if __name__ == '__main__':
    csv = sys.argv[1] if len(sys.argv) > 1 else 'processed_data.csv'
    main(csv)
