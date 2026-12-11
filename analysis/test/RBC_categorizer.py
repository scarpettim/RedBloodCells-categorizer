#!/usr/bin/env python3
# ============================================================================
# RBC_categorizer.py  --  Analisi dati post-testing Chula-RBC-12 (stile ROOT)
# ============================================================================
# Estetica grafica di ROOT (CERN framework)
#
# Input di default (rispetto alla root del progetto Imaging_RedBloodCells-main):
#   1. analisi/test/results/risultati_per_etichetta.csv
#   2. results/test/cells_all.csv
#   3. analisi/train/results/modello_logistico.json   (opzionale: thr + Plot 10)
#   4. results/train/cells_good.csv                   (opzionale: Plot 10)
#
# Output (in analisi/test/results/grafici/):
#   - riepilogo_metriche_test.csv
#   - 1_matrice_migrazione_conteggi.png               (scala LogZ, stile ROOT)
#   - 2_matrice_migrazione_percentuale.png            (normalizzata per riga %)
#   - 3_performance_purezza_efficienze.png            (3 pad + Wilson 1-sigma)
#   - 4_scatter_purezza_vs_efficienza.png             (Purezza vs Eff. Algoritmo)
#   - 5_yield_ratio_classi.png                        (N_pred/N_vero, stile cYield)
#   - 6_motivi_errore_classi.png                      (barre impilate, asse dinamico)
#   - 7_distribuzione_classi.png                      (Vere vs Predette, LogY)
#   - 8_profilo_descrittori_corrette_vs_errate.png    (3x2 Media +/- RMS su SD#2)
#   - 9_confidenza_softmax.png                        (se colonna prob presente)
#   - 10_descrittori_confusioni.png + .csv            (se modello + train presenti)
#
# Richiede: Python 3 con numpy, pandas, matplotlib.
# Uso (dalla root del progetto o da qualsiasi cartella):
#   python3 analisi/test/RBC_finder.py
#   python3 analisi/test/RBC_finder.py --thr 0.50 --pdf
# ============================================================================

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 1. COSTANTI DI DOMINIO (12 classi valide Chula-RBC-12, esclusa classe 10)
# ----------------------------------------------------------------------------
VALID_CLASSES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12]
CLASS_SHORT = {
    0: "0:Norm",  1: "1:Macro", 2: "2:Micro", 3: "3:Sfero",
    4: "4:Bers",  5: "5:Stom",  6: "6:Oval",  7: "7:Dacr",
    8: "8:Burr",  9: "9:Schis", 11: "11:Ipoc", 12: "12:Ellit",
}
CLASS_FULL = {
    0: "Normale",     1: "Macrocita",   2: "Microcita",   3: "Sferocita",
    4: "Bersaglio",   5: "Stomatocita", 6: "Ovalocita",   7: "Dacriocita",
    8: "Burr cell",   9: "Schistocita", 11: "Ipocromia",  12: "Ellittocita",
}
# Colori e marker distinti per lo scatter plot (pieni 0..6, vuoti 7..11 come ROOT 20..28)
CLASS_COLORS = [
    "#1f5fd0", "#d62728", "#2ca02c", "#ff7f0e",
    "#c020c0", "#008b8b", "#7a42f4", "#008060",
    "#e34a8a", "#9a9b00", "#1790d0", "#558b00",
]
CLASS_MARKERS = ["o", "s", "^", "v", "*", "D", "P", "o", "s", "^", "D", "X"]
EXTRA_COLS = ["Ignota", "Non trov.", "Unita"]
EXTRA_ROWS = ["10:Inclassificabile", "Esiti Categorizzati\nnon verificabili\n(Senza Label)"]


KEY_DESCRIPTORS = [
    ("Area",        r"Area [$\mathrm{px}^2$]"),
    ("AspectRatio", "AspectRatio"),
    ("Convexity",   r"Convexity (clip $\leq 1$)"),
    ("Solidity",    "Solidity"),
    ("CenterRatio", "CenterRatio"),
    ("FDdev",       "FDdev (Fourier)"),
]
PROB_CANDIDATES = ["prob", "prob_max", "max_prob", "p_max", "confidenza", "probabilita"]


# ----------------------------------------------------------------------------
# 2. STILE GRAFICO ISPIRATO A ROOT
# ----------------------------------------------------------------------------
def apply_root_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": "black",
        "axes.linewidth": 1.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "legend.frameon": True,
        "legend.edgecolor": "black",
        "legend.facecolor": "white",
        "legend.framealpha": 1.0,
        "legend.fancybox": False,
        "savefig.facecolor": "white",
    })


def save_fig(fig, out_dir: Path, stem: str, save_pdf: bool = False):
    fig.savefig(out_dir / f"{stem}.png", dpi=180, bbox_inches="tight")
    if save_pdf:
        fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def wilson_err_pct(k: float, n: float) -> float:
    """Semi-ampiezza dell'intervallo binomiale di Wilson a 1-sigma (z=1) in [%]."""
    if n <= 0:
        return 0.0
    p = np.clip(k / n, 0.0, 1.0)
    return float(100.0 * np.sqrt((p * (1.0 - p)) / n + 1.0 / (4.0 * n * n)) / (1.0 + 1.0 / n))


def find_col(columns, candidates):
    return next((c for c in candidates if c in columns), None)


def descriptor_families(train_good: pd.DataFrame, desc_list: list, thr: float = 0.9) -> dict:
    """Raggruppa descrittori fortemente correlati (|rho Spearman| >= thr) sul training."""
    rho = train_good[desc_list].rank().corr().abs().fillna(0.0)
    fam = {d: {d} for d in desc_list}
    for a in desc_list:
        for b in desc_list:
            if a != b and rho.loc[a, b] >= thr:
                u = fam[a] | fam[b]
                for x in u:
                    fam[x] = u
    names = {}
    for d in desc_list:
        members = [x for x in desc_list if x in fam[d]]
        if len(members) == 1:
            names[d] = d
        elif "AspectRatio" in members:
            names[d] = f"Allungamento ({len(members)} descr.)"
        else:
            names[d] = " / ".join(members)
    return names


# ----------------------------------------------------------------------------
# 3. LETTURA DATI, MATRICE DI MIGRAZIONE E CALCOLO METRICHE
# ----------------------------------------------------------------------------
def load_and_compute(res_csv: Path):
    df_raw = pd.read_csv(res_csv)
    col_esito = find_col(df_raw.columns, ["esito"])
    col_true = find_col(df_raw.columns, ["gruppo_vero", "class", "true_class"])
    col_pred = find_col(df_raw.columns, ["gruppo_assegnato", "pred", "pred_class"])
    col_img = find_col(df_raw.columns, ["image"])
    col_cell = find_col(df_raw.columns, ["cella", "cell"])
    col_prob = find_col(df_raw.columns, PROB_CANDIDATES)

    if not all([col_esito, col_true, col_pred]):
        raise ValueError(
            f"Colonne richieste (esito, gruppo_vero, gruppo_assegnato) mancanti in {res_csv}. "
            f"Trovate: {list(df_raw.columns)}"
        )

    df = pd.DataFrame({
        "esito_clean": df_raw[col_esito].astype(str).str.strip(),
        "c_true": pd.to_numeric(df_raw[col_true], errors="coerce"),
        "c_pred_raw": pd.to_numeric(df_raw[col_pred], errors="coerce"),
        "img_id": pd.to_numeric(df_raw[col_img], errors="coerce") if col_img else np.nan,
        "cell_id": pd.to_numeric(df_raw[col_cell], errors="coerce") if col_cell else np.nan,
        "p_max": pd.to_numeric(df_raw[col_prob], errors="coerce") if col_prob else np.nan,
    })

    # Filtro di validita': esclude "esclusa*" (bordo, bastoncino) e separa le 12 classi dalla classe 10
    not_excl = ~df["esito_clean"].str.startswith("esclusa")
    is_valid = not_excl & (df["c_true"].isin(VALID_CLASSES))
    valid = df.loc[is_valid].copy()
    valid["c_true"] = valid["c_true"].astype(int)
    if valid.empty:
        raise ValueError(f"Nessuna etichetta valida trovata in {res_csv}.")

    # Matrice principale 12 x 15 + isoletta superiore 2 x 15 ([10:Inclassificabile, Non classificate])
    n_cls = len(VALID_CLASSES)
    n_x = n_cls + len(EXTRA_COLS)
    idx_of = {c: i for i, c in enumerate(VALID_CLASSES)}
    col_ign, col_nf, col_uni = n_cls, n_cls + 1, n_cls + 2

    mig = np.zeros((n_cls, n_x), dtype=int)
    mig_extra = np.zeros((len(EXTRA_ROWS), n_x), dtype=int)
    pred_code = np.full(len(valid), -1, dtype=int)  # 0..12 classe, -1 ignota, -2 non trov, -3 unita

    for k, (ct, es, cp) in enumerate(zip(valid["c_true"], valid["esito_clean"], valid["c_pred_raw"])):
        yi = idx_of[ct]
        if es == "non trovata":
            mig[yi, col_nf] += 1
            pred_code[k] = -2
        elif es == "unita":
            mig[yi, col_uni] += 1
            pred_code[k] = -3
        elif es == "ignota":
            mig[yi, col_ign] += 1
            pred_code[k] = -1
        elif pd.notna(cp) and int(round(cp)) in idx_of:
            cpi = int(round(cp))
            mig[yi, idx_of[cpi]] += 1
            pred_code[k] = cpi
        else:
            mig[yi, col_ign] += 1
            pred_code[k] = -1

    valid["pred_code"] = pred_code

    # Popola riga 0 dell'isoletta superiore: "10:Inclassificabile"
    df_c10 = df.loc[not_excl & (df["c_true"] == 10)]
    for es, cp in zip(df_c10["esito_clean"], df_c10["c_pred_raw"]):
        if es == "non trovata":
            mig_extra[0, col_nf] += 1
        elif es == "unita":
            mig_extra[0, col_uni] += 1
        elif es == "ignota":
            mig_extra[0, col_ign] += 1
        elif pd.notna(cp) and int(round(cp)) in idx_of:
            mig_extra[0, idx_of[int(round(cp))]] += 1
        else:
            mig_extra[0, col_ign] += 1


    # Calcolo metriche per classe (Purezza, Eff. Algoritmo, Eff. Metodo, Yield Ratio, Errori)
    rows_metrics = []
    err_bd = {k: np.zeros(n_cls) for k in ("top1", "top2", "other", "ignota", "segm")}
    top1_short = [""] * n_cls
    mig_norm = np.zeros_like(mig, dtype=float)

    for i, c in enumerate(VALID_CLASSES):
        diag = float(mig[i, i])
        tot_col = float(mig[:, i].sum())
        tot_eval = float(mig[i, : col_ign + 1].sum())  # 12 classi + Ignota
        tot_all = float(mig[i, :].sum())               # + Non trov. + Unita
        if tot_all > 0:
            mig_norm[i, :] = (mig[i, :] / tot_all) * 100.0

        pur = (diag / tot_col) * 100.0 if tot_col > 0 else 0.0
        eff_alg = (diag / tot_eval) * 100.0 if tot_eval > 0 else 0.0
        eff_met = (diag / tot_all) * 100.0 if tot_all > 0 else 0.0

        wrong = sorted([(mig[i, j], j) for j in range(n_cls) if j != i and mig[i, j] > 0], reverse=True)
        top1_desc = "-"
        if tot_all > 0:
            if len(wrong) >= 1:
                c_w1 = VALID_CLASSES[wrong[0][1]]
                err_bd["top1"][i] = (wrong[0][0] / tot_all) * 100.0
                top1_short[i] = CLASS_SHORT[c_w1]
                top1_desc = f"{CLASS_FULL[c_w1]} ({wrong[0][0]})"
            if len(wrong) >= 2:
                err_bd["top2"][i] = (wrong[1][0] / tot_all) * 100.0
            if len(wrong) >= 3:
                err_bd["other"][i] = (sum(w[0] for w in wrong[2:]) / tot_all) * 100.0
            err_bd["ignota"][i] = (mig[i, col_ign] / tot_all) * 100.0
            err_bd["segm"][i] = ((mig[i, col_nf] + mig[i, col_uni]) / tot_all) * 100.0

        rows_metrics.append({
            "id_classe": c,
            "classe": CLASS_FULL[c],
            "short": CLASS_SHORT[c],
            "diag": int(diag),
            "tot_pred_col": int(tot_col),
            "tot_valutate": int(tot_eval),
            "tot_valide_sd2": int(tot_all),
            "purezza_pct": pur,
            "err_purezza_pct": wilson_err_pct(diag, tot_col),
            "eff_alg_pct": eff_alg,
            "err_eff_alg_pct": wilson_err_pct(diag, tot_eval),
            "eff_met_pct": eff_met,
            "err_eff_met_pct": wilson_err_pct(diag, tot_all),
            "yield_alg": (tot_col / tot_eval) if tot_eval > 0 else 0.0,
            "yield_met": (tot_col / tot_all) if tot_all > 0 else 0.0,
            "top1_confusione": top1_desc,
        })

    metrics_df = pd.DataFrame(rows_metrics)
    summary = {
        "n_raw": len(df_raw),
        "n_excluded": int((~is_valid).sum()),
        "n_valid": len(valid),
        "n_eval": int(mig[:, : col_ign + 1].sum()),
        "n_classif": int(mig[:, :n_cls].sum()),
        "n_diag": int(np.trace(mig[:, :n_cls])),
        "n_ignota": int(mig[:, col_ign].sum()),
        "n_notfound": int(mig[:, col_nf].sum()),
        "n_unita": int(mig[:, col_uni].sum()),
        "has_prob": col_prob is not None and valid["p_max"].notna().any(),
    }
    return valid, mig, mig_norm, mig_extra, metrics_df, err_bd, top1_short, summary


def compute_unlabeled_row(cells_csv: Path, model_json: Path, thr: float) -> np.ndarray:
    """Classifica le cellule interne di SD#2 senza label (senza_etichetta==1, no bordo/bastoncino)."""
    n_cls = len(VALID_CLASSES)
    n_x = n_cls + len(EXTRA_COLS)
    row_unlab = np.zeros(n_x, dtype=int)
    if not cells_csv.exists() or not model_json.exists():
        return row_unlab

    with open(model_json, encoding="utf-8") as f:
        model = json.load(f)

    cells = pd.read_csv(cells_csv)
    D = model["descrittori"]
    if not all(c in cells.columns for c in ["senza_etichetta", "bordo", "bastoncino"] + D):
        return row_unlab

    no_lab = pd.to_numeric(cells["senza_etichetta"], errors="coerce").fillna(0) == 1
    no_edge = pd.to_numeric(cells["bordo"], errors="coerce").fillna(0) == 0
    no_fib = pd.to_numeric(cells["bastoncino"], errors="coerce").fillna(0) == 0
    sub = cells.loc[no_lab & no_edge & no_fib].copy()
    if sub.empty:
        return row_unlab

    if "Convexity" in sub.columns:
        sub["Convexity"] = pd.to_numeric(sub["Convexity"], errors="coerce").clip(upper=1.0)
    mu = np.asarray(model["media"], dtype=float)
    sd = np.asarray(model["dev_std"], dtype=float)
    sd_safe = np.where(sd == 0, 1.0, sd)
    W = np.asarray(model["pesi"], dtype=float)
    b_vec = np.asarray(model["costanti"], dtype=float)
    gruppi = [int(g) for g in model["gruppi"]]

    for j, d in enumerate(D):
        sub[d] = pd.to_numeric(sub[d], errors="coerce").fillna(mu[j])

    X = sub[D].to_numpy(dtype=float)
    Z = (X - mu) / sd_safe
    S = Z @ W.T + b_vec
    S -= S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)

    p_max = P.max(axis=1)
    best_idx = P.argmax(axis=1)
    idx_of = {c: i for i, c in enumerate(VALID_CLASSES)}
    col_ign = n_cls

    for pm, bi in zip(p_max, best_idx):
        g = gruppi[bi]
        if pm >= thr and g in idx_of:
            row_unlab[idx_of[g]] += 1
        else:
            row_unlab[col_ign] += 1
    return row_unlab


def print_report(metrics_df: pd.DataFrame, s: dict):
    nv = s["n_valid"]
    print("\n" + "=" * 108)
    print("                RISULTATI ANALISI CLASSIFICAZIONE RBC (SD#2) - STILE FOOT + CHULA")
    print("=" * 108)
    print(
        f"Righe CSV totali: {s['n_raw']} | Escluse (bordo/bastoncino/cl.10): {s['n_excluded']} | Valide SD#2: {nv}\n"
        f"Valutate dal modello: {s['n_eval']} | Ignote (-1): {s['n_ignota']} ({100*s['n_ignota']/nv:.1f}%)"
        f" | Non trovate: {s['n_notfound']} ({100*s['n_notfound']/nv:.1f}%)"
        f" | Unite: {s['n_unita']} ({100*s['n_unita']/nv:.1f}%)"
    )
    print("-" * 108)
    print(
        f"{'Classe':<16}{'Purezza [%]':>15}{'Eff.Alg [%]':>15}{'Eff.Met [%]':>15}"
        f"{'Yield(Alg)':>12}{'Yield(Met)':>12}   Top-1 Confusione (N)"
    )
    print("-" * 108)
    for r in metrics_df.itertuples(index=False):
        print(
            f"{f'{r.id_classe} {r.classe}':<16}"
            f"{f'{r.purezza_pct:.1f}+/-{r.err_purezza_pct:.1f}':>15}"
            f"{f'{r.eff_alg_pct:.1f}+/-{r.err_eff_alg_pct:.1f}':>15}"
            f"{f'{r.eff_met_pct:.1f}+/-{r.err_eff_met_pct:.1f}':>15}"
            f"{r.yield_alg:>12.2f}{r.yield_met:>12.2f}   {r.top1_confusione}"
        )
    print("-" * 108)
    acc_cls = 100.0 * s["n_diag"] / s["n_classif"] if s["n_classif"] > 0 else 0.0
    acc_eval = 100.0 * s["n_diag"] / s["n_eval"] if s["n_eval"] > 0 else 0.0
    print(f"Accuratezza su classificate (no -1): {acc_cls:.2f}% ({s['n_diag']}/{s['n_classif']})")
    print(f"Accuratezza su valutate (incl. -1):  {acc_eval:.2f}% ({s['n_diag']}/{s['n_eval']})")
    print(f"Efficienza globale pipeline SD#2:    {100.0*s['n_diag']/nv:.2f}% ({s['n_diag']}/{nv})")
    print(f"Macro-media Purezza:                 {metrics_df.loc[metrics_df['tot_pred_col'] > 0, 'purezza_pct'].mean():.2f}%")
    print(f"Macro-media Eff. Algoritmo:          {metrics_df.loc[metrics_df['tot_valutate'] > 0, 'eff_alg_pct'].mean():.2f}%")
    print(f"Macro-media Eff. Metodo (Totale):    {metrics_df.loc[metrics_df['tot_valide_sd2'] > 0, 'eff_met_pct'].mean():.2f}%")
    print("=" * 108 + "\n")


# ----------------------------------------------------------------------------
# 4. FUNZIONI DI PLOTTING (Plot 1..10)
# ----------------------------------------------------------------------------
def plot_migration(mat_main: np.ndarray, mat_extra: np.ndarray, is_pct: bool, out_dir: Path, save_pdf: bool):
    n_cls, n_x = len(VALID_CLASSES), mat_main.shape[1]
    n_ext = mat_extra.shape[0]
    x_labels = [CLASS_SHORT[c] for c in VALID_CLASSES] + EXTRA_COLS
    y_labels_main = [CLASS_SHORT[c] for c in VALID_CLASSES]

    fig, (ax_top, ax_main) = plt.subplots(
        2, 1, figsize=(11.5, 10.2), sharex=True,
        gridspec_kw={"height_ratios": [n_ext, n_cls], "hspace": 0.07},
    )

    thr_zero = 0.005 if is_pct else 0
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad(color="#fafafa")

    if is_pct:
        norm = plt.Normalize(vmin=0.0, vmax=100.0)
        cbar_lbl, stem = "Frazione di riga [%]", "2_matrice_migrazione_percentuale"
        title = "Matrice di Migrazione RBC su SD#2 (Normalizzata per Riga [%])"
    else:
        vmax = max(10.0, float(max(mat_main.max(), mat_extra.max())))
        norm = LogNorm(vmin=0.8, vmax=vmax)
        cbar_lbl, stem = "Conteggi (scala LogZ)", "1_matrice_migrazione_conteggi"
        title = "Matrice di Migrazione RBC su SD#2 (Conteggi Assoluti)"

    def draw_block(ax, mat, y_labs, is_top=False):
        nr = mat.shape[0]
        masked = np.ma.masked_where(mat <= thr_zero, mat)
        im = ax.imshow(masked, origin="lower", cmap=cmap, norm=norm, aspect="equal", zorder=2)

        ax.set_xticks(np.arange(-0.5, n_x, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, nr, 1), minor=True)
        ax.grid(which="minor", color="#d0d0d0", linestyle="-", linewidth=0.7, zorder=3)
        ax.tick_params(which="minor", length=0)

        for yi in range(nr):
            for xi in range(n_x):
                val = mat[yi, xi]
                if val <= thr_zero:
                    continue
                r, g, b, _ = cmap(norm(val))
                txt_col = "white" if (0.299 * r + 0.587 * g + 0.114 * b) < 0.50 else "#111111"
                is_diag = (not is_top) and (xi == yi)
                ax.text(xi, yi, f"{val:.1f}" if is_pct else f"{int(val)}", ha="center", va="center",
                        fontsize=8.2 if is_pct else 8.8, fontweight="bold" if is_diag else "normal",
                        color=txt_col, zorder=4)

        ax.axvline(n_cls - 0.5, color="#cc0000", lw=2.2, zorder=5)
        ax.set_yticks(range(nr))
        ax.set_yticklabels(y_labs)
        ax.set_xlim(-0.5, n_x - 0.5)
        ax.set_ylim(-0.5, nr - 0.5)
        return im

    draw_block(ax_top, mat_extra, EXTRA_ROWS, is_top=True)
    im_main = draw_block(ax_main, mat_main, y_labels_main, is_top=False)

    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.set_title(title, pad=12)

    ax_main.set_xticks(range(n_x))
    ax_main.set_xticklabels(x_labels, rotation=45, ha="right")
    ax_main.set_xlabel("Categoria Ricostruito dal Modello  |  Esiti non Categorizzati")
    fig.supylabel("Categoria Vera (Ematologo)  |  Controllo non verificabile", x=0.02, fontsize=10.5)

    cbar = fig.colorbar(im_main, ax=[ax_top, ax_main], pad=0.02, fraction=0.032)
    cbar.set_label(cbar_lbl)
    save_fig(fig, out_dir, stem, save_pdf)



def plot_performance_bars(metrics_df: pd.DataFrame, out_dir: Path, save_pdf: bool):
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.6), sharey=True)
    x = np.arange(len(VALID_CLASSES))
    specs = [
        ("purezza_pct", "err_purezza_pct", "Purezza (Diagonale / Colonna)", "Purezza [%]", "#3cb44b"),
        ("eff_alg_pct", "err_eff_alg_pct", "Efficienza Algoritmo (Diagonale / Valutate)", "Efficienza [%]", "#f58231"),
        ("eff_met_pct", "err_eff_met_pct", "Efficienza del Metodo (Diagonale / Tot. Valide)", "Efficienza [%]", "#4292c6"),
    ]
    for ax, (cv, ce, title, ylabel, color) in zip(axes, specs):
        vals, errs = metrics_df[cv].to_numpy(), metrics_df[ce].to_numpy()
        ax.grid(True, axis="y", ls=":", color="#cccccc", zorder=0)
        ax.bar(x, vals, width=0.65, color=color, edgecolor="black", lw=0.8, zorder=2)
        ax.errorbar(x, vals, yerr=errs, fmt="none", ecolor="black", elinewidth=1.2, capsize=3, zorder=3)
        ax.axhline(100.0, color="#666666", ls="--", lw=1.0, zorder=1)
        for xi, v, e in zip(x, vals, errs):
            ax.text(xi, min(113.0, v + e + 2.2), f"{v:.1f}", ha="center", va="bottom", fontsize=8.0)
        ax.set_xticks(x); ax.set_xticklabels(metrics_df["short"], rotation=90)
        ax.set_ylim(0, 122); ax.set_title(title, fontsize=10.5)
        ax.set_ylabel(ylabel); ax.set_xlabel("Classe RBC")

    fig.suptitle(r"Performance Riconoscimento RBC su SD#2 (errori binomiali Wilson $1\sigma$)", y=1.01, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, out_dir, "3_performance_purezza_efficienze", save_pdf)


def plot_scatter_pur_eff(metrics_df: pd.DataFrame, out_dir: Path, save_pdf: bool):
    fig, ax = plt.subplots(figsize=(10.8, 7.6))
    ax.grid(True, ls=":", color="#cccccc", zorder=0)
    ax.plot([0, 100], [0, 100], ls="--", color="#888888", lw=1.1, zorder=1)

    for i, r in enumerate(metrics_df.itertuples(index=False)):
        if r.tot_valutate == 0 or r.tot_pred_col == 0:
            continue
        mfc = CLASS_COLORS[i] if i < 7 else "white"
        ax.errorbar(
            r.eff_alg_pct, r.purezza_pct,
            xerr=r.err_eff_alg_pct, yerr=r.err_purezza_pct,
            fmt=CLASS_MARKERS[i], color=CLASS_COLORS[i], mfc=mfc, mew=1.6,
            markersize=8.5, elinewidth=1.4, capsize=3,
            label=f"{r.id_classe}: {r.classe}", zorder=3,
        )
        ax.annotate(f"{r.id_classe}", (r.eff_alg_pct, r.purezza_pct),
                    xytext=(5, 5), textcoords="offset points",
                    fontsize=9, fontweight="bold", color=CLASS_COLORS[i], zorder=4)

    ax.set_xlim(0, 108); ax.set_ylim(0, 108)
    ax.set_xlabel("Efficienza Algoritmo [%]"); ax.set_ylabel("Purezza [%]")
    ax.set_title(r"Purezza vs Efficienza Algoritmo su SD#2 (errori binomiali Wilson $1\sigma$)")
    ax.legend(title="Classi RBC (Chula-12)", bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8.8)
    save_fig(fig, out_dir, "4_scatter_purezza_vs_efficienza", save_pdf)


def plot_yield_ratio(metrics_df: pd.DataFrame, out_dir: Path, save_pdf: bool):
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    x = np.arange(len(VALID_CLASSES))
    y_alg, y_met = metrics_df["yield_alg"].to_numpy(), metrics_df["yield_met"].to_numpy()
    ymax = max(1.35, float(max(y_alg.max(), y_met.max())) * 1.28)

    ax.grid(True, axis="y", ls=":", color="#cccccc", zorder=0)
    ax.bar(x, y_alg, width=0.72, color="#4292c6", edgecolor="black", lw=0.7,
           label=r"$N_{\mathrm{pred}} / N_{\mathrm{valutate}}$ (Classificatore)", zorder=2)

    for xi, va, vm in zip(x, y_alg, y_met):
        if va > 0:
            ax.text(xi, va + 0.025 * ymax, f"{va:.2f}", ha="center", va="bottom",
                    fontsize=8.5, color="#084594", fontweight="bold")
        if vm > 0:
            ax.hlines(vm, xi - 0.36, xi + 0.36, color="#ff7f0e", lw=3.6, zorder=4)
            off = 0.025 * ymax if abs(va - vm) >= 0.11 * ymax else -0.055 * ymax
            ax.text(xi, max(0.02, vm + off), f"{vm:.2f}", ha="center",
                    va="bottom" if off > 0 else "top", fontsize=8.2, color="#c95b00", fontweight="bold", zorder=5)

    ax.axhline(1.0, color="#d62728", ls="--", lw=1.8, zorder=3)
    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([0], [0], color="#ff7f0e", lw=3.6), Line2D([0], [0], color="#d62728", lw=1.8, ls="--")]
    labels += [r"$N_{\mathrm{pred}} / N_{\mathrm{valide\ SD\#2}}$ (Pipeline completa)", "Resa ideale (= 1.00)"]

    ax.set_xticks(x); ax.set_xticklabels(metrics_df["short"], rotation=90)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Classe RBC"); ax.set_ylabel(r"$N_{\mathrm{pred}} / N_{\mathrm{vero}}$")
    ax.set_title(r"Rapporto di Resa per Classe ($N_{\mathrm{pred}} / N_{\mathrm{vero}}$)")
    ax.legend(handles, labels, loc="upper right", fontsize=8.8)
    save_fig(fig, out_dir, "5_yield_ratio_classi", save_pdf)


def plot_error_breakdown(metrics_df: pd.DataFrame, err_bd: dict, top1_short: list, out_dir: Path, save_pdf: bool):
    fig, ax = plt.subplots(figsize=(12.2, 6.4))
    x = np.arange(len(VALID_CLASSES))
    ax.grid(True, axis="y", ls=":", color="#cccccc", zorder=0)

    stack_spec = [
        ("top1",   "#257de0", "1ª confusione più frequente"),
        ("top2",   "#f47230", "2ª confusione più frequente"),
        ("other",  "#00b894", "Altri gruppi sbagliati"),
        ("ignota", "#999999", "Ignota (sotto soglia thr)"),
        ("segm",   "#f2c200", "Segmentazione (non trov. / unita)"),
    ]
    bottom = np.zeros(len(VALID_CLASSES))
    for key, col, lbl in stack_spec:
        ax.bar(x, err_bd[key], width=0.68, bottom=bottom, color=col, edgecolor="white", lw=0.9, label=lbl, zorder=2)
        bottom += err_bd[key]

    ymax = min(115.0, max(50.0, float(bottom.max()) * 1.18 + 8.0))  # FIX: asse dinamico (non bloccato a 75%)
    for i, tot_e in enumerate(bottom):
        ax.text(i, tot_e + 1.5, f"{tot_e:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        if err_bd["top1"][i] >= 10.0 and top1_short[i]:
            ax.text(i, err_bd["top1"][i] * 0.5, top1_short[i], ha="center", va="center",
                    fontsize=7.5, color="white", fontweight="bold")

    ax.set_xticks(x); ax.set_xticklabels(metrics_df["short"], rotation=90)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Classe RBC"); ax.set_ylabel("Frazione di etichette valide [%]")
    ax.set_title("Scomposizione Motivi d'Errore per Classe (altezza = 100% − Eff. Metodo)")
    ax.legend(title="Causale Errore", bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8.5)
    save_fig(fig, out_dir, "6_motivi_errore_classi", save_pdf)


def plot_class_distributions(metrics_df: pd.DataFrame, out_dir: Path, save_pdf: bool):
    fig, ax = plt.subplots(figsize=(10.8, 6.0))
    n = len(VALID_CLASSES)
    edges = np.arange(n + 1) - 0.5
    v_tot, v_eval, v_pred = (
        metrics_df["tot_valide_sd2"].to_numpy(),
        metrics_df["tot_valutate"].to_numpy(),
        metrics_df["tot_pred_col"].to_numpy(),
    )

    ax.grid(True, axis="y", which="both", ls=":", color="#dddddd", zorder=0)
    ax.stairs(v_tot, edges, color="#555555", ls=":", lw=2.0, label=f"Tot. valide SD#2 (N={v_tot.sum()})", zorder=2)
    ax.stairs(v_eval, edges, color="#1f5fd0", ls="-", lw=2.0, label=f"Valutate dal modello (N={v_eval.sum()})", zorder=3)
    ax.stairs(v_pred, edges, color="#d62728", ls="--", lw=2.0, label=f"Predette in 12 classi (N={v_pred.sum()})", zorder=4)
    ax.set_yscale("log")
    ax.set_ylim(0.5, max(10, int(max(v_tot.max(), v_eval.max(), v_pred.max()))) * 4.5)
    ax.set_xticks(range(n)); ax.set_xticklabels(metrics_df["short"], rotation=90)
    ax.set_xlabel("Classe RBC"); ax.set_ylabel("Conteggi")
    ax.set_title("Distribuzione Classi Vere vs Predette (SD#2)")
    ax.legend(loc="upper right", fontsize=9)
    save_fig(fig, out_dir, "7_distribuzione_classi", save_pdf)


def plot_descriptor_profiles(valid: pd.DataFrame, cells_csv: Path, out_dir: Path, save_pdf: bool):
    if not cells_csv.exists():
        print(f"[AVVISO] {cells_csv} non trovato -> Plot 8 saltato.")
        return

    cells = pd.read_csv(cells_csv)
    col_cell = find_col(cells.columns, ["cell", "cella"])
    desc_cols = [d for d, _ in KEY_DESCRIPTORS]
    if "image" not in cells.columns or not col_cell or not all(d in cells.columns for d in desc_cols):
        print(f"[AVVISO] Colonne descrittori mancanti in {cells_csv} -> Plot 8 saltato.")
        return

    cells = cells.copy()
    cells["Convexity"] = pd.to_numeric(cells["Convexity"], errors="coerce").clip(upper=1.0)
    cells["img_id"] = pd.to_numeric(cells["image"], errors="coerce")
    cells["cell_id"] = pd.to_numeric(cells[col_cell], errors="coerce")
    cells = cells.dropna(subset=["img_id", "cell_id"]).drop_duplicates(subset=["img_id", "cell_id"])
    cells[["img_id", "cell_id"]] = cells[["img_id", "cell_id"]].astype(int)

    eval_df = valid[(valid["pred_code"] >= -1) & valid["img_id"].notna() & valid["cell_id"].notna()].copy()
    eval_df[["img_id", "cell_id"]] = eval_df[["img_id", "cell_id"]].astype(int)
    joined = eval_df.merge(cells[["img_id", "cell_id"] + desc_cols], on=["img_id", "cell_id"], how="inner")
    if joined.empty:
        print("[AVVISO] Nessun match nel join (image, cell) con cells_all.csv -> Plot 8 saltato.")
        return

    joined["is_ok"] = joined["pred_code"] == joined["c_true"]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))
    x = np.arange(len(VALID_CLASSES))
    labels = [CLASS_SHORT[c] for c in VALID_CLASSES]

    for idx, (ax, (dname, dtitle)) in enumerate(zip(axes.flat, KEY_DESCRIPTORS)):
        ax.grid(True, ls=":", color="#cccccc", zorder=0)
        ok_x, ok_m, ok_s, er_x, er_m, er_s = [], [], [], [], [], []
        for ci, c in enumerate(VALID_CLASSES):
            sub_c = joined[joined["c_true"] == c]
            v_ok = pd.to_numeric(sub_c.loc[sub_c["is_ok"], dname], errors="coerce").dropna()
            v_er = pd.to_numeric(sub_c.loc[~sub_c["is_ok"], dname], errors="coerce").dropna()
            if len(v_ok) > 0:
                ok_x.append(ci - 0.16); ok_m.append(v_ok.mean()); ok_s.append(v_ok.std(ddof=1) if len(v_ok) > 1 else 0.0)
            if len(v_er) > 0:
                er_x.append(ci + 0.16); er_m.append(v_er.mean()); er_s.append(v_er.std(ddof=1) if len(v_er) > 1 else 0.0)

        if ok_x:
            ax.errorbar(ok_x, ok_m, yerr=ok_s, fmt="o", color="#1f5fd0", ms=5.5, lw=1.4, capsize=2.5,
                        label=r"Corrette (Media $\pm$ RMS)", zorder=3)
        if er_x:
            ax.errorbar(er_x, er_m, yerr=er_s, fmt="s", color="#d62728", ms=5.0, lw=1.4, capsize=2.5,
                        label=r"Errate/Ignote (Media $\pm$ RMS)", zorder=3)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=90, fontsize=8.5)
        ax.set_title(dtitle, fontsize=10.5); ax.set_ylabel(dtitle)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8.2)

    fig.suptitle(f"Profilo 6 Descrittori Morfologici su SD#2: Corrette vs Errate (N={len(joined)})",
                 y=1.01, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, out_dir, "8_profilo_descrittori_corrette_vs_errate", save_pdf)
    print(f"[INFO] Join completato su {len(joined)} cellule con {cells_csv} -> salvato Plot 8.")


def plot_softmax_confidence(valid: pd.DataFrame, thr: float, out_dir: Path, save_pdf: bool):
    sub = valid[(valid["pred_code"] >= -1) & valid["p_max"].notna()]
    if sub.empty:
        return
    p_ok = sub.loc[sub["pred_code"] == sub["c_true"], "p_max"].to_numpy()
    p_err = sub.loc[sub["pred_code"] != sub["c_true"], "p_max"].to_numpy()

    fig, ax = plt.subplots(figsize=(10.0, 5.8))
    bins = np.linspace(0.0, 1.0, 51)
    ax.grid(True, axis="y", which="both", ls=":", color="#dddddd", zorder=0)
    ax.hist(p_ok, bins=bins, histtype="stepfilled", color="#3cb44b", alpha=0.28, edgecolor="#1c7a2a", lw=1.8,
            label=f"Corrette (N={len(p_ok)})", zorder=2)
    ax.hist(p_err, bins=bins, histtype="stepfilled", color="#d62728", alpha=0.25, edgecolor="#b01010", lw=1.8,
            label=f"Errate / Ignote (N={len(p_err)})", zorder=3)
    ax.axvline(thr, color="black", ls="--", lw=1.8, label=f"Soglia ignota (thr = {thr:.2f})", zorder=4)
    ax.set_yscale("log"); ax.set_xlim(0.0, 1.0); ax.set_ylim(bottom=0.5)
    ax.set_xlabel(r"Confidenza Softmax ($p_{\max}$)"); ax.set_ylabel("Conteggi")
    ax.set_title("Distribuzione Confidenza Softmax: Predizioni Corrette vs Errate/Ignote")
    ax.legend(loc="upper left", fontsize=9)
    save_fig(fig, out_dir, "9_confidenza_softmax", save_pdf)


def plot_descriptor_confusions(
    valid: pd.DataFrame, cells_csv: Path, model_json: Path, train_good_csv: Path, out_dir: Path, save_pdf: bool
):
    """Grafico 4 di grafici_test.py ripulito dai bug (0 errori, NaN, chiavi mancanti, bassa statistica)."""
    for p, desc in [(model_json, "modello_logistico.json"), (cells_csv, "cells_all.csv"), (train_good_csv, "cells_good.csv")]:
        if not p.exists():
            print(f"[AVVISO] {desc} ({p}) non trovato -> Plot 10 saltato.")
            return

    with open(model_json, encoding="utf-8") as f:
        model = json.load(f)

    D = model["descrittori"]
    W = pd.DataFrame(model["pesi"], index=[int(g) for g in model["gruppi"]], columns=D)
    mu = np.asarray(model["media"], dtype=float)
    sd_safe = np.where(np.asarray(model["dev_std"], dtype=float) == 0, 1.0, np.asarray(model["dev_std"], dtype=float))

    # Training: clipping Convexity + fillna mediana (coerente con regressione_logistica.py)
    good = pd.read_csv(train_good_csv)
    good["class"] = pd.to_numeric(good["class"], errors="coerce")
    if "Convexity" in good.columns:
        good["Convexity"] = pd.to_numeric(good["Convexity"], errors="coerce").clip(upper=1.0)
    train_medians = {}
    for d in D:
        good[d] = pd.to_numeric(good[d], errors="coerce")
        med = good[d].median()
        train_medians[d] = 0.0 if pd.isna(med) else float(med)
        good[d] = good[d].fillna(train_medians[d])

    # Test: indicizzazione sicura su (image, cell) + gestione NaN
    cells = pd.read_csv(cells_csv)
    col_cell = find_col(cells.columns, ["cell", "cella"])
    if "image" not in cells.columns or not col_cell or not all(d in cells.columns for d in D):
        print(f"[AVVISO] Colonne modello mancanti in {cells_csv} -> Plot 10 saltato.")
        return

    if "Convexity" in cells.columns:
        cells["Convexity"] = pd.to_numeric(cells["Convexity"], errors="coerce").clip(upper=1.0)
    for d in D:
        cells[d] = pd.to_numeric(cells[d], errors="coerce").fillna(train_medians[d])
    cells["img_id"] = pd.to_numeric(cells["image"], errors="coerce")
    cells["cell_id"] = pd.to_numeric(cells[col_cell], errors="coerce")
    cells = cells.dropna(subset=["img_id", "cell_id"]).drop_duplicates(subset=["img_id", "cell_id"])
    cells[["img_id", "cell_id"]] = cells[["img_id", "cell_id"]].astype(int)
    cidx = cells.set_index(["img_id", "cell_id"])

    family = descriptor_families(good, D, thr=0.9)
    n_of = valid.groupby("c_true").size().to_dict()

    fig, axes = plt.subplots(3, 4, figsize=(17.5, 11.2))
    tab_rows = []

    for ax, c in zip(axes.flat, VALID_CLASSES):
        # FIX 1: guardia per classi con 0 confusioni di gruppo (evita IndexError)
        v = valid[(valid["c_true"] == c) & (valid["pred_code"] >= 0) & (valid["pred_code"] != c)]
        if v.empty:
            ax.text(0.5, 0.5, "Nessuna confusione\nsul test", ha="center", va="center", fontsize=10, color="#555555")
            ax.set_title(f"{CLASS_FULL[c]} (0 errori di gruppo)", loc="left", fontsize=9.5)
            ax.set_xticks([]); ax.set_yticks([])
            tab_rows.append((CLASS_FULL[c], "-", 0, 0.0, "nessuna confusione"))
            continue

        b = int(v["pred_code"].value_counts().index[0])
        sel = v[(v["pred_code"] == b) & v["img_id"].notna() & v["cell_id"].notna()]
        # FIX 2: filtra solo chiavi presenti in cells_all.csv (evita KeyError)
        keys = [(int(im), int(ce)) for im, ce in zip(sel["img_id"], sel["cell_id"]) if (int(im), int(ce)) in cidx.index]
        if not keys or c not in W.index or b not in W.index:
            ax.text(0.5, 0.5, "Descrittori non disponibili", ha="center", va="center", fontsize=9, color="#555555")
            ax.set_title(f"{CLASS_FULL[c]} → {CLASS_FULL[b]}", loc="left", fontsize=9.5)
            ax.set_xticks([]); ax.set_yticks([])
            continue

        Z = (cidx.loc[keys, D].to_numpy(dtype=float) - mu) / sd_safe
        good_c = good.loc[good["class"] == c, D].to_numpy(dtype=float)
        Zref = ((good_c - mu) / sd_safe).mean(axis=0) if len(good_c) > 0 else np.zeros(len(D))

        contrib = pd.Series(((W.loc[b] - W.loc[c]).to_numpy(dtype=float) * (Z - Zref)).mean(axis=0), index=D)
        contrib = contrib.groupby(contrib.index.map(family)).sum()
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:5][::-1]

        ax.grid(True, axis="x", ls=":", color="#cccccc", zorder=0)
        ax.barh(range(len(top)), top.values, color=["#f47230" if val > 0 else "#257de0" for val in top.values],
                edgecolor="black", lw=0.6, height=0.62, zorder=2)
        ax.axvline(0.0, color="black", lw=0.9, zorder=3)

        lim = max(1.0, float(np.abs(top.values).max()) * 1.48)
        for yi, val in enumerate(top.values):
            pad = 0.03 * lim
            ax.text(val + (pad if val >= 0 else -pad), yi, f"{val:+.1f}",
                    va="center", ha="left" if val >= 0 else "right", fontsize=7.8)
        ax.set_xlim(-lim, lim); ax.set_yticks(range(len(top))); ax.set_yticklabels(top.index, fontsize=8.3)

        share = 100.0 * len(keys) / n_of.get(c, 1)
        low_stat = "  [N basso!]" if len(keys) < 5 else ""
        ax.set_title(f"{CLASS_FULL[c]} → {CLASS_FULL[b]}\n{len(keys)} cell., {share:.0f}% del gruppo{low_stat}",
                     loc="left", fontsize=9.2)
        tab_rows.append((CLASS_FULL[c], CLASS_FULL[b], len(keys), round(share, 2),
                         ", ".join(f"{d} {x:+.2f}" for d, x in top[::-1].items())))

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="#f47230", edgecolor="black", lw=0.6),
        plt.Rectangle((0, 0), 1, 1, facecolor="#257de0", edgecolor="black", lw=0.6),
    ]
    fig.legend(handles, ["spinge verso il gruppo sbagliato", "tira verso il gruppo vero"],
               loc="upper right", ncol=2, fontsize=9, bbox_to_anchor=(0.99, 0.995))

    fams = sorted({v for v in family.values() if v not in D})
    note = "; ".join(f"{f} = " + ", ".join(d for d in D if family[d] == f) for f in fams)
    fig.suptitle(
        "Per ogni gruppo: confusione più frequente sul test e top-5 contributi dei descrittori "
        "(rispetto al prototipo medio del training)", x=0.01, ha="left", fontsize=11.5, fontweight="bold",
    )
    if note:
        fig.text(0.01, 0.004, "Descrittori correlati sommati (|rho| >= 0.9): " + note, fontsize=8, color="#444444")

    fig.tight_layout(rect=(0, 0.022, 1, 0.955))
    save_fig(fig, out_dir, "10_descrittori_confusioni", save_pdf)
    pd.DataFrame(
        tab_rows, columns=["gruppo_vero", "assegnato_al_posto", "cellule", "percento_del_gruppo", "contributi_top5"]
    ).to_csv(out_dir / "10_descrittori_confusioni.csv", index=False)
    print(f"[INFO] Salvato Plot 10 (descrittori confusioni) + CSV in {out_dir}.")


# ----------------------------------------------------------------------------
# 5. MAIN CLI
# ----------------------------------------------------------------------------
def main():
    here = Path(__file__).resolve().parent        # analisi/test/
    root = here.parent.parent                     # Imaging_RedBloodCells-main/

    ap = argparse.ArgumentParser(description="Analisi dati post-testing Chula-RBC-12 (stile ROOT/FOOT).")
    ap.add_argument("--results", default=str(here / "results" / "risultati_per_etichetta.csv"))
    ap.add_argument("--cells-test", default=str(root / "results" / "test" / "cells_all.csv"))
    ap.add_argument("--model", default=str(root / "analysis" / "train" / "results" / "modello_logistico.json"))
    ap.add_argument("--train-good", default=str(root / "results" / "train" / "cells_good.csv"))
    ap.add_argument("--out", default=str(here / "results" / "grafici"))
    ap.add_argument("--thr", type=float, default=None, help="Soglia ignota (default: da modello_logistico.json o 0.40)")
    ap.add_argument("--pdf", action="store_true", help="Esporta anche copia vettoriale .pdf di tutti i grafici")
    args = ap.parse_args()

    res_csv, cells_csv = Path(args.results), Path(args.cells_test)
    model_json, train_good_csv = Path(args.model), Path(args.train_good)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    thr = args.thr
    if thr is None:
        thr = 0.40
        if model_json.exists():
            try:
                with open(model_json, encoding="utf-8") as f:
                    thr = float(json.load(f).get("soglia_ignota", 0.40))
            except Exception:
                pass

    apply_root_style()
    valid, mig, mig_norm, mig_extra, metrics_df, err_bd, top1_short, summary = load_and_compute(res_csv)
    mig_extra[1] = compute_unlabeled_row(cells_csv, model_json, thr)
    mig_extra_norm = np.zeros_like(mig_extra, dtype=float)
    for r_idx in range(len(EXTRA_ROWS)):
        tot_r = float(mig_extra[r_idx].sum())
        if tot_r > 0:
            mig_extra_norm[r_idx] = (mig_extra[r_idx] / tot_r) * 100.0

    print_report(metrics_df, summary)
    for r_idx, r_name in enumerate(EXTRA_ROWS):
        tot_r = int(mig_extra[r_idx].sum())
        ign_r = int(mig_extra[r_idx, len(VALID_CLASSES)])
        pct_i = (100.0 * ign_r / tot_r) if tot_r > 0 else 0.0
        print(f"Riga diagnostica [{r_name:<19}]: totale = {tot_r:4d} | finite in Ignota = {ign_r:4d} ({pct_i:.1f}%)")
    metrics_df.to_csv(out_dir / "riepilogo_metriche_test.csv", index=False)

    plot_migration(mig, mig_extra, is_pct=False, out_dir=out_dir, save_pdf=args.pdf)
    plot_migration(mig_norm, mig_extra_norm, is_pct=True, out_dir=out_dir, save_pdf=args.pdf)
    plot_performance_bars(metrics_df, out_dir=out_dir, save_pdf=args.pdf)
    plot_scatter_pur_eff(metrics_df, out_dir=out_dir, save_pdf=args.pdf)
    plot_yield_ratio(metrics_df, out_dir=out_dir, save_pdf=args.pdf)
    plot_error_breakdown(metrics_df, err_bd, top1_short, out_dir=out_dir, save_pdf=args.pdf)
    plot_class_distributions(metrics_df, out_dir=out_dir, save_pdf=args.pdf)
    plot_descriptor_profiles(valid, cells_csv, out_dir=out_dir, save_pdf=args.pdf)
    if summary["has_prob"]:
        plot_softmax_confidence(valid, thr=thr, out_dir=out_dir, save_pdf=args.pdf)
    plot_descriptor_confusions(valid, cells_csv, model_json, train_good_csv, out_dir=out_dir, save_pdf=args.pdf)

    print(f"[OK] Analisi completata. Grafici e tabelle salvati in: {out_dir}")


if __name__ == "__main__":
    main()
