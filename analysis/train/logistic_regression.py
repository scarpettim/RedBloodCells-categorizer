# =====================================================================
#  ASSEGNAZIONE AI GRUPPI CON LA REGRESSIONE LOGISTICA (training)
#  Il metodo e' spiegato in analisi/logistica/METODO.md.
#
#  Per ogni gruppo c il modello calcola un punteggio
#       s_c = b_c + somma_d  w_cd * z_d
#  dove z_d e' il descrittore d standardizzato ((valore - media) / dev. std.
#  sul training). I 12 punteggi diventano probabilita' con la funzione
#  softmax: p_c = exp(s_c) / somma_k exp(s_k). La cellula va al gruppo con la
#  probabilita' piu' alta; se nessun gruppo supera la soglia, e' "ignota".
#
#  I pesi w e b si imparano dal training minimizzando l'entropia incrociata
#  (cioe' rendendo il piu' alta possibile la probabilita' del gruppo giusto),
#  con due accorgimenti:
#   - ogni gruppo pesa allo stesso modo (i gruppi piccoli contano quanto le
#     cellule normali, che sono molte di piu');
#   - una penalita' L2 sui pesi, che evita pesi enormi.
#  L'ottimizzazione e' a discesa del gradiente (Adam), scritta con numpy.
#
#  Il peso standardizzato w_cd si legge cosi': di quanto sale il punteggio del
#  gruppo c se il descrittore d sale di una deviazione standard. Positivo =
#  valori alti del descrittore spingono verso il gruppo; negativo = lo
#  allontanano. Attenzione: tra descrittori molto correlati (per esempio
#  StdDev e Roughness) il peso si divide, quindi vanno letti insieme.
#
#  Richiede: Python 3 con pandas, numpy e matplotlib.
#  Uso:      python3 analisi/logistica/regressione_logistica.py
#            (opzioni: --input percorso/cells_good.csv  --out cartella)
#  Output in analisi/logistica/results/:
#     modello_logistico.json        medie, deviazioni standard, pesi e soglia:
#                                   tutto quello che serve per applicarlo al test
#     pesi_per_gruppo.csv           tabella gruppo x descrittore dei pesi standardizzati
#     descrittori_per_gruppo.txt    per ogni gruppo i descrittori con i pesi piu' forti
#     scelta_soglia.txt             confronto tra le soglie per l'"ignota"
#     prestazioni_training.txt      efficienza e purezza per gruppo, sul training e
#                                   su vetrini mai visti, e matrice di migrazione
#     pesi_per_gruppo.png           i pesi in una mappa a colori
#     matrice_migrazione_training.png
# =====================================================================

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

VALID_CLASSES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12]
CLASS_NAMES = {
    0: "Normale", 1: "Macrocita", 2: "Microcita", 3: "Sferocita",
    4: "Bersaglio", 5: "Stomatocita", 6: "Ovalocita", 7: "Dacriocita",
    8: "Burr cell", 9: "Schistocita", 11: "Ipocromia", 12: "Ellittocita",
}
# Gli stessi descrittori del metodo dei range: tutti quelli della macro tranne
# le misure di dimensione che ripetono l'area.
DESCRIPTORS = (
    ["Area", "Formfactor", "Roundness", "AspectRatio", "Convexity", "Solidity",
     "Compactness", "Mean", "StdDev", "Skew", "Roughness", "Uniformity",
     "Entropy", "CenterRatio", "FDdev"]
    + [f"FDp{u}" for u in range(2, 9)]
    + [f"FDm{u}" for u in range(1, 9)]
)
L2 = 1e-3            # penalita' sui pesi
STEPS = 3000         # passi di ottimizzazione
LR = 0.05            # passo di apprendimento (Adam)
THRESHOLDS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7]   # soglie provate per l'"ignota"
TOP_K = 4            # descrittori mostrati per gruppo in descrittori_per_gruppo.txt

INK, INK2 = "#191919", "#666666"


# ---------------------------------------------------------------------
#  Modello
# ---------------------------------------------------------------------
def fit(X, y):
    """Allena il modello. Restituisce un dizionario con medie, dev. std., pesi W (gruppi x descrittori) e b."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    K, (n, D) = len(VALID_CLASSES), Z.shape
    idx = np.searchsorted(VALID_CLASSES, y)
    Y = np.zeros((n, K)); Y[np.arange(n), idx] = 1.0
    counts = Y.sum(axis=0)
    sw = (n / (K * counts))[idx]                 # ogni gruppo pesa allo stesso modo
    sw = sw / sw.sum()

    W = np.zeros((K, D)); b = np.zeros(K)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, STEPS + 1):
        S = Z @ W.T + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) * sw[:, None]                # gradiente dell'entropia incrociata pesata
        gW = G.T @ Z + L2 * W
        gb = G.sum(axis=0)
        mW = b1 * mW + (1 - b1) * gW; vW = b2 * vW + (1 - b2) * gW ** 2
        mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb ** 2
        W -= LR * (mW / (1 - b1 ** t)) / (np.sqrt(vW / (1 - b2 ** t)) + eps)
        b -= LR * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
    return {"mu": mu, "sd": sd, "W": W, "b": b}


def predict_proba(model, X):
    Z = (X - model["mu"]) / model["sd"]
    S = Z @ model["W"].T + model["b"]
    S -= S.max(axis=1, keepdims=True)
    P = np.exp(S)
    return P / P.sum(axis=1, keepdims=True)


def predict(model, X, thr):
    P = predict_proba(model, X)
    best = P.argmax(axis=1)
    return np.where(P.max(axis=1) >= thr, np.array(VALID_CLASSES)[best], -1)


def scores(y, pred):
    rows = []
    for c in VALID_CLASSES:
        tot = (y == c).sum()
        ass = (pred == c).sum()
        ok = ((y == c) & (pred == c)).sum()
        eff = ok / tot if tot else np.nan
        pur = ok / ass if ass else np.nan
        f1 = 2 * eff * pur / (eff + pur) if eff and pur else 0.0
        rows.append((c, tot, ass, ok, eff, pur, f1))
    return pd.DataFrame(rows, columns=["class", "cellule", "assegnate", "corrette",
                                       "efficienza", "purezza", "F1"])


def pick_threshold(model, X, y):
    """Prova le soglie THRESHOLDS e restituisce quella con l'F1 medio piu' alto, piu' le righe del confronto."""
    lines, best = [], None
    for thr in THRESHOLDS:
        pred = predict(model, X, thr)
        s = scores(y, pred)
        f1 = s["F1"].mean()
        lines.append(f"{thr:<10.2f}{np.mean(pred == -1):>9.1%}{s['efficienza'].mean():>12.1%}"
                     f"{s['purezza'].mean():>10.1%}{f1:>8.3f}")
        if best is None or f1 > best[0]:
            best = (f1, thr)
    return best[1], lines


def slide_folds(images, k=5, block=5):
    """Divide le immagini in k parti a blocchi di `block` immagini consecutive (stesso vetrino nella stessa parte)."""
    blocks = (np.asarray(images) - 1) // block
    ub = np.unique(blocks)
    fold_of = {bb: i % k for i, bb in enumerate(ub)}
    return np.array([fold_of[bb] for bb in blocks])


# ---------------------------------------------------------------------
def main():
    here = Path(__file__).resolve().parent
    root = here.parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(root / "results" / "train" / "cells_good.csv"))
    ap.add_argument("--out", default=str(here / "results"))

    a = ap.parse_args()
    csv_path = Path(a.input)
    if not csv_path.exists():
        raise SystemExit(f"ERRORE: non trovo {csv_path}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    sub = df[df["class"].isin(VALID_CLASSES)].copy()
    if "motivo" in sub.columns:
        sub = sub[sub["motivo"].isna() | (sub["motivo"] == "")]
    sub["Convexity"] = sub["Convexity"].clip(upper=1.0)
    for d in DESCRIPTORS:
        sub[d] = sub[d].fillna(sub[d].median())
    X = sub[DESCRIPTORS].to_numpy(float)
    y = sub["class"].to_numpy()
    print(f"Cellule usate: {len(sub)} (da {csv_path})")

    # 1) modello su tutto il training e scelta della soglia per l'"ignota"
    model = fit(X, y)
    THR, tlines = pick_threshold(model, X, y)
    lines = ["SCELTA DELLA SOGLIA PER L'IGNOTA (sulle cellule di training)", "",
             "Una cellula e' ignota se nessun gruppo ha probabilita' almeno pari alla soglia.",
             "Per ogni soglia: quota di ignote, ed efficienza, purezza e F1 medi sui 12 gruppi.", "",
             f"{'Soglia':<10}{'ignote':>9}{'efficienza':>12}{'purezza':>10}{'F1':>8}"] + tlines + [
             "", f"Scelta: {THR:.2f} (F1 medio piu' alto)."
             + ("  Con soglia 0 ogni cellula va al gruppo piu' probabile: nessuna ignota." if THR == 0 else ""),
             "Attenzione: sono valori sul training, ottimistici. Il giudizio vero e' sul test."]
    (out / "scelta_soglia.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    pred = predict(model, X, THR)

    # 2) prova su vetrini mai visti
    fold = slide_folds(sub["image"])
    pred_cv = np.empty(len(sub), int)
    for k in range(5):
        tr, te = fold != k, fold == k
        m_k = fit(X[tr], y[tr])
        thr_k, _ = pick_threshold(m_k, X[tr], y[tr])
        pred_cv[te] = predict(m_k, X[te], thr_k)

    # 3) modello salvato, per applicarlo al test
    json.dump({
        "descrittori": DESCRIPTORS,
        "gruppi": VALID_CLASSES,
        "media": model["mu"].round(8).tolist(),
        "dev_std": model["sd"].round(8).tolist(),
        "pesi": model["W"].round(6).tolist(),
        "costanti": model["b"].round(6).tolist(),
        "soglia_ignota": THR,
        "nota": "z = (valore - media) / dev_std; punteggio_c = costante_c + somma(pesi_c * z); "
                "probabilita' = softmax dei punteggi; ignota se la probabilita' massima < soglia_ignota. "
                "Convexity va tagliata a 1 prima di applicarlo.",
    }, open(out / "modello_logistico.json", "w"), indent=1)

    # 4) pesi per gruppo
    Wdf = pd.DataFrame(model["W"], index=[f"{c} {CLASS_NAMES[c]}" for c in VALID_CLASSES], columns=DESCRIPTORS)
    Wdf.round(3).to_csv(out / "pesi_per_gruppo.csv")
    t = ["DESCRITTORI CON I PESI PIU' FORTI PER OGNI GRUPPO (regressione logistica)", "",
         "Peso standardizzato: di quanto sale il punteggio del gruppo se il descrittore sale di una",
         "deviazione standard. + = valori alti spingono verso il gruppo, - = lo allontanano.",
         "Tra descrittori molto correlati il peso si divide: vanno letti insieme.",
         "Tabella completa in pesi_per_gruppo.csv.", ""]
    for c in VALID_CLASSES:
        w = Wdf.loc[f"{c} {CLASS_NAMES[c]}"]
        top = w.reindex(w.abs().sort_values(ascending=False).index)[:TOP_K]
        t.append(f"{str(c) + ' ' + CLASS_NAMES[c]:<16}" + ",  ".join(f"{d} {v:+.2f}" for d, v in top.items()))
    (out / "descrittori_per_gruppo.txt").write_text("\n".join(t) + "\n", encoding="utf-8")

    # 5) prestazioni
    s, s_cv = scores(y, pred), scores(y, pred_cv)
    labels = VALID_CLASSES + [-1]
    mig = pd.crosstab(pd.Series(y, name="vero"), pd.Series(pred, name="assegnato")) \
            .reindex(index=VALID_CLASSES, columns=labels, fill_value=0)
    t = [f"PRESTAZIONI DELLA REGRESSIONE LOGISTICA (soglia per l'ignota {THR:.2f})", "",
         "training: modello costruito e provato sulle stesse cellule (ottimistico);",
         "vetrini nuovi: modello costruito su 4/5 dei vetrini di training e provato sul restante 1/5,",
         "a turno (5 volte), con tutto il metodo rifatto ogni volta: e' la stima di cosa aspettarsi dal test.", "",
         f"{'':<18}{'':>8}{'--- training ---':>24}{'--- vetrini nuovi ---':>26}",
         f"{'Gruppo':<18}{'cellule':>8}{'efficienza':>12}{'purezza':>12}{'efficienza':>13}{'purezza':>13}"]
    for (_, r), (_, rc) in zip(s.iterrows(), s_cv.iterrows()):
        t.append(f"{str(int(r['class'])) + ' ' + CLASS_NAMES[int(r['class'])]:<18}{int(r['cellule']):>8}"
                 f"{r['efficienza']:>12.1%}{r['purezza']:>12.1%}{rc['efficienza']:>13.1%}{rc['purezza']:>13.1%}")
    t.append(f"{'Media':<18}{'':>8}{s['efficienza'].mean():>12.1%}{s['purezza'].mean():>12.1%}"
             f"{s_cv['efficienza'].mean():>13.1%}{s_cv['purezza'].mean():>13.1%}")
    t.append(f"{'F1 medio':<18}{'':>8}{s['F1'].mean():>24.3f}{s_cv['F1'].mean():>26.3f}")
    t += ["", f"Ignote: {np.mean(pred == -1):.1%} sul training, {np.mean(pred_cv == -1):.1%} sui vetrini nuovi.", "",
          "MATRICE DI MIGRAZIONE SUL TRAINING (righe = gruppo vero, colonne = gruppo assegnato, -1 = ignota)", "",
          mig.rename(index=lambda c: f"{c} {CLASS_NAMES[c]}").to_string()]
    (out / "prestazioni_training.txt").write_text("\n".join(t) + "\n", encoding="utf-8")

    # 6) grafici
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK})

    div = LinearSegmentedColormap.from_list("div", ["#1757ac", "#efefef", "#c93a3b"])
    vmax = float(np.ceil(np.abs(Wdf.values).max()))
    fig, ax = plt.subplots(figsize=(15, 6.4))
    im = ax.imshow(Wdf.values, cmap=div, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(DESCRIPTORS))); ax.set_xticklabels(DESCRIPTORS, rotation=45, ha="right")
    ax.set_yticks(range(len(VALID_CLASSES))); ax.set_yticklabels(Wdf.index)
    for i in range(Wdf.shape[0]):
        for j in range(Wdf.shape[1]):
            v = Wdf.values[i, j]
            if abs(v) >= 0.5:
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 * vmax else INK)
    ax.set_title("Pesi standardizzati della regressione logistica (numeri solo dove |peso| >= 0,5)",
                 loc="left", fontsize=10.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("allontana dal gruppo  <-  0  ->  spinge verso il gruppo")
    fig.tight_layout()
    fig.savefig(out / "pesi_per_gruppo.png", dpi=150)
    plt.close(fig)

    pct = mig.div(mig.sum(axis=1), axis=0) * 100
    seq = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#519ced", "#1757ac", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(11, 7.5))
    im = ax.imshow(pct.values, cmap=seq, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([f"{c} {CLASS_NAMES[c]}" for c in VALID_CLASSES] + ["ignota"], rotation=40, ha="right")
    ax.set_yticks(range(len(VALID_CLASSES)))
    ax.set_yticklabels([f"{c} {CLASS_NAMES[c]}" for c in VALID_CLASSES])
    for i in range(pct.shape[0]):
        for j in range(pct.shape[1]):
            v = pct.values[i, j]
            if v >= 0.5:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 55 else INK)
    ax.set_xlabel("gruppo assegnato dal modello"); ax.set_ylabel("gruppo vero (Chula)")
    ax.set_title(f"Training: dove finiscono le cellule di ogni gruppo (% della riga, regressione logistica)",
                 loc="left", fontsize=10.5)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).set_label("% delle cellule del gruppo vero")
    fig.tight_layout()
    fig.savefig(out / "matrice_migrazione_training.png", dpi=150)
    plt.close(fig)

    print(f"\nRisultati salvati in {out}")


if __name__ == "__main__":
    main()
