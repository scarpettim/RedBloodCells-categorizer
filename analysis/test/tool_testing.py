# =====================================================================
#  VALUTAZIONE SUL TEST DELLA REGRESSIONE LOGISTICA
#
#  Applica al test il modello costruito sul training, SENZA imparare niente
#  dal test:
#   1. legge modello_logistico.json (medie, deviazioni standard, pesi,
#      costanti e soglia per l'ignota, tutti calcolati sul training);
#   2. legge i descrittori delle cellule del test (results/test/cells_all.csv,
#      scritto da Macros/RBC_finder.ijm lanciata sulle immagini di test);
#   3. standardizza i descrittori con medie e deviazioni standard DEL TRAINING,
#      calcola le probabilita' dei 12 gruppi e assegna ogni cellula al gruppo
#      piu' probabile, o all'ignota se la probabilita' piu' alta e' sotto la soglia;
#   4. solo alla fine confronta con le etichette di Chula (results/test/labels.csv).
#
#  Regole (roadmap/Criteri_di_esclusione.md, "Regole della fase di test"),
#  per ogni etichetta di Chula dei gruppi 0-12:
#   - esclusa se la sua cellula tocca il bordo o il bastoncino;
#   - "non trovata" se non cade in nessuna cellula, nemmeno entro 5 px;
#   - "unita" se la sua cellula contiene altre etichette;
#   - altrimenti "trovata" (snapped comprese): la cellula viene classificata.
#  Le etichette di classe 10 sono un controllo: non entrano nelle efficienze,
#  si conta quante finiscono tra le ignote; se vengono assegnate a un gruppo
#  contano come errori nella purezza di quel gruppo.
#
#  Definizioni (sommando su tutte le immagini, per ogni gruppo):
#   efficienza di segmentazione  = trovate / etichette (escluse le escluse)
#   efficienza di identificazione = corrette / trovate
#   efficienza totale             = corrette / etichette
#   purezza = corrette / etichette trovate (di qualunque gruppo, classe 10
#             compresa) assegnate a quel gruppo
#
#  Richiede: Python 3 con pandas e numpy.
#  Uso:      python3 analysis/test/tool_testing.py
#            (opzioni: --test cartella con cells_all.csv e labels.csv,
#                      --modello percorso di modello_logistico.json, --out cartella)
#  Output in analysis/logistica/risultati_test/:
#     risultati_per_etichetta.csv   una riga per etichetta di Chula: gruppo vero,
#                                   esito, gruppo assegnato e probabilita',
#                                   probabilita' del gruppo vero, secondo gruppo
#     prestazioni_test.csv          efficienze e purezza per gruppo
#     matrice_migrazione_test.csv   righe = gruppo vero, colonne = gruppo assegnato,
#                                   "ignota", "non trovata", "unita"
#     riepilogo_test.txt            tutto quanto sopra in forma leggibile, piu' il
#                                   controllo sulla classe 10 e sulle probabilita'
# =====================================================================

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CLASS_NAMES = {
    0: "Normale", 1: "Macrocita", 2: "Microcita", 3: "Sferocita",
    4: "Bersaglio", 5: "Stomatocita", 6: "Ovalocita", 7: "Dacriocita",
    8: "Burr cell", 9: "Schistocita", 10: "Non categorizzata", 11: "Ipocromia",
    12: "Ellittocita",
}


def nome(c):
    return f"{c} {CLASS_NAMES[c]}" if c in CLASS_NAMES else "ignota"


def probabilita(model, cells):
    """Matrice (cellule x gruppi) delle probabilita', con medie, dev. std. e pesi del training."""
    X = cells[model["descrittori"]].to_numpy(float)
    Z = (X - np.array(model["media"])) / np.array(model["dev_std"])
    S = Z @ np.array(model["pesi"]).T + np.array(model["costanti"])
    S -= S.max(axis=1, keepdims=True)
    P = np.exp(S)
    return P / P.sum(axis=1, keepdims=True)


def mostra(percorso, root):
    """Percorso relativo alla cartella del progetto, se ci sta dentro (cosi' il riepilogo non dipende dal computer)."""
    try:
        return str(Path(percorso).resolve().relative_to(root))
    except ValueError:
        return str(percorso)


def main():
    here = Path(__file__).resolve().parent
    root = here.parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=str(root / "results" / "test"))
    ap.add_argument("--modello", default=str(here.parent / "train" / "results" / "modello_logistico.json"))
    ap.add_argument("--out", default=str(here / "results"))
    a = ap.parse_args()
    test, out = Path(a.test), Path(a.out)
    if not (test / "cells_all.csv").exists():
        raise SystemExit(f"ERRORE: non trovo {test / 'cells_all.csv'}. Far girare prima la macro ImageJ.")

    out.mkdir(parents=True, exist_ok=True)

    model = json.load(open(a.modello))
    gruppi = model["gruppi"]
    soglia = model["soglia_ignota"]

    # 1) classificazione di tutte le cellule segmentate del test
    cells = pd.read_csv(test / "cells_all.csv")
    cells["Convexity"] = cells["Convexity"].clip(upper=1.0)
    P = probabilita(model, cells)
    order = np.argsort(-P, axis=1)
    g_arr = np.array(gruppi)
    cells["p_max"] = P[np.arange(len(P)), order[:, 0]]
    cells["assegnato"] = np.where(cells["p_max"] >= soglia, g_arr[order[:, 0]], -1)
    cells["secondo"] = g_arr[order[:, 1]]
    cells["p_secondo"] = P[np.arange(len(P)), order[:, 1]]
    prob = pd.DataFrame(P, columns=gruppi)

    # 1b) OUTPUT DI PRODUZIONE (sempre generato, indipendente dai label)
    escl = (cells.get("bordo", 0) == 1) | (cells.get("bastoncino", 0) == 1)
    pred_prod = pd.DataFrame({
        "image": cells["image"],
        "cell": cells["cell"],
        "X": cells["X"] if "X" in cells.columns else np.nan,
        "Y": cells["Y"] if "Y" in cells.columns else np.nan,
        "stato": np.where(escl, "esclusa", "valutata"),
        "gruppo_assegnato": np.where(escl, -2, cells["assegnato"]),
        "nome_gruppo": [
            "Esclusa" if e else nome(int(g))
            for e, g in zip(escl, cells["assegnato"])
        ],
        "prob_assegnato": np.where(escl, np.nan, cells["p_max"].round(4)),
        "secondo_gruppo": np.where(escl, "", cells["secondo"]),
        "prob_secondo": np.where(escl, np.nan, cells["p_secondo"].round(4)),
    })
    pred_prod.to_csv(out / "predizioni_cellule.csv", index=False)

    val_prod = pred_prod[pred_prod["stato"] == "valutata"]
    riep_rows = []
    for g in gruppi + [-1]:
        cnt = int((val_prod["gruppo_assegnato"] == g).sum())
        riep_rows.append({
            "gruppo": g,
            "nome": nome(g),
            "conteggio": cnt,
            "percentuale": round(100.0 * cnt / len(val_prod), 2) if len(val_prod) else 0.0,
        })
    pd.DataFrame(riep_rows).to_csv(out / "riepilogo_campione.csv", index=False)

    if not (test / "labels.csv").exists():
        print(f"[MODALITA' PRODUZIONE] Nessun labels.csv trovato in {test}.")
        print(f"Predizioni autonome e formula morfologica salvate in {out}")
        return

    # 2) VALIDAZIONE CON ETICHETTE DI CHULA (solo se labels.csv e' presente)
    lab = pd.read_csv(test / "labels.csv")
    lab = lab[lab["class"].between(0, 12)].reset_index(drop=True)
    idx = cells.reset_index().set_index(["image", "cell"])["index"]
    rows = []
    for _, r in lab.iterrows():
        c = int(r["class"])
        base = {"image": int(r.image), "x": int(r.x), "y": int(r.y), "gruppo_vero": c,
                "nome_gruppo_vero": CLASS_NAMES[c], "snapped": int(r.snapped), "cella": "",
                "gruppo_assegnato": "", "prob_assegnato": np.nan, "prob_gruppo_vero": np.nan,
                "secondo_gruppo": "", "prob_secondo": np.nan}
        if pd.isna(r.cell):
            rows.append({**base, "esito": "non trovata"}); continue
        k = idx[(int(r.image), int(r.cell))]
        cl = cells.loc[k]
        base["cella"] = int(r.cell)
        if cl["bordo"] == 1:
            rows.append({**base, "esito": "esclusa (bordo)"}); continue
        if cl["bastoncino"] == 1:
            rows.append({**base, "esito": "esclusa (bastoncino)"}); continue
        if cl["unite"] == 1:
            rows.append({**base, "esito": "unita"}); continue
        ass = int(cl["assegnato"])
        base.update({"gruppo_assegnato": ass, "prob_assegnato": round(float(cl["p_max"]), 4),
                     "secondo_gruppo": int(cl["secondo"]), "prob_secondo": round(float(cl["p_secondo"]), 4)})
        if c in gruppi:
            base["prob_gruppo_vero"] = round(float(prob.loc[k, c]), 4)
        if ass == -1:
            esito = "ignota"
        elif c == 10:
            esito = "classe 10 assegnata a un gruppo"
        elif ass == c:
            esito = "corretta"
        else:
            esito = "gruppo sbagliato"
        rows.append({**base, "esito": esito})
    R = pd.DataFrame(rows)
    R.to_csv(out / "risultati_per_etichetta.csv", index=False)

    # 3) prestazioni per gruppo
    valid = R[~R["esito"].str.startswith("esclusa")]
    trovate_tutte = valid[valid["esito"].isin(["corretta", "gruppo sbagliato", "ignota", "classe 10 assegnata a un gruppo"])]
    perf = []
    for c in gruppi:
        v = valid[valid.gruppo_vero == c]
        n = len(v)
        trov = v["esito"].isin(["corretta", "gruppo sbagliato", "ignota"]).sum()
        corr = (v["esito"] == "corretta").sum()
        assegn = (trovate_tutte["gruppo_assegnato"] == c).sum()
        perf.append({
            "gruppo": nome(c), "etichette": n,
            "non_trovate": (v["esito"] == "non trovata").sum(), "unite": (v["esito"] == "unita").sum(),
            "trovate": trov, "corrette": corr, "ignote": (v["esito"] == "ignota").sum(),
            "assegnate_al_gruppo": assegn,
            "eff_segmentazione": trov / n if n else np.nan,
            "eff_identificazione": corr / trov if trov else np.nan,
            "eff_totale": corr / n if n else np.nan,
            "purezza": corr / assegn if assegn else np.nan,
        })
    perf = pd.DataFrame(perf)
    perf.round(4).to_csv(out / "prestazioni_test.csv", index=False)

    # 4) matrice di migrazione: righe = gruppo vero (piu' la classe 10 come controllo)
    def colonna(e, g):
        if e in ("non trovata", "unita"):
            return e
        return "ignota" if g == -1 else nome(int(g))
    vv = valid.copy()
    vv["colonna"] = [colonna(e, g) for e, g in zip(vv["esito"], vv["gruppo_assegnato"].replace("", -1))]
    righe = [nome(c) for c in gruppi] + ["10 Non categorizzata (controllo)"]
    vv["riga"] = [nome(c) if c in gruppi else "10 Non categorizzata (controllo)" for c in vv.gruppo_vero]
    colonne = [nome(c) for c in gruppi] + ["ignota", "non trovata", "unita"]
    mig = pd.crosstab(vv["riga"], vv["colonna"]).reindex(index=righe, columns=colonne, fill_value=0)
    mig.to_csv(out / "matrice_migrazione_test.csv")

    # 5) riepilogo leggibile
    pct = lambda x: "-" if pd.isna(x) else f"{100 * x:.1f}%"
    t = ["RISULTATI SUL TEST - regressione logistica", "",
         f"Modello: {mostra(a.modello, root)} (costruito sul training, applicato senza ritocchi)",
         f"Soglia per l'ignota: {soglia}",
         f"Etichette di Chula dei gruppi 0-12 nel test: {len(R)}; escluse: bordo {(R.esito == 'esclusa (bordo)').sum()}, "
         f"bastoncino {(R.esito == 'esclusa (bastoncino)').sum()}; valutate: {len(valid)}.", "",
         "EFFICIENZE E PUREZZA PER GRUPPO", "",
         f"{'Gruppo':<18}{'etich.':>7}{'non tr.':>8}{'unite':>7}{'trovate':>8}{'corrette':>9}{'ignote':>7}"
         f"{'segm.':>8}{'ident.':>8}{'totale':>8}{'purezza':>9}"]
    for _, r in perf.iterrows():
        t.append(f"{r.gruppo:<18}{r.etichette:>7}{r.non_trovate:>8}{r.unite:>7}{r.trovate:>8}{r.corrette:>9}{r.ignote:>7}"
                 f"{pct(r.eff_segmentazione):>8}{pct(r.eff_identificazione):>8}{pct(r.eff_totale):>8}{pct(r.purezza):>9}")
    t.append(f"{'Media sui gruppi':<64}{pct(perf.eff_segmentazione.mean()):>8}{pct(perf.eff_identificazione.mean()):>8}"
             f"{pct(perf.eff_totale.mean()):>8}{pct(perf.purezza.mean()):>9}")
    tot = perf[["etichette", "trovate", "corrette"]].sum()
    t.append(f"{'Tutte le etichette':<64}{pct(tot.trovate / tot.etichette):>8}{pct(tot.corrette / tot.trovate):>8}"
             f"{pct(tot.corrette / tot.etichette):>8}")
    t += ["", "segm. = trovate / etichette;  ident. = corrette / trovate;  totale = corrette / etichette;",
          "purezza = corrette / cellule trovate assegnate al gruppo (classe 10 compresa).", ""]

    c10 = valid[valid.gruppo_vero == 10]
    c10t = c10[c10["esito"].isin(["ignota", "classe 10 assegnata a un gruppo"])]
    t += ["CONTROLLO SULLA CLASSE 10 (non categorizzata)", "",
          f"Etichette di classe 10 valutate: {len(c10)}; non trovate o unite: {len(c10) - len(c10t)}; trovate: {len(c10t)}.",
          f"Di quelle trovate, ignote: {(c10t.esito == 'ignota').sum()}"
          + (f" ({pct((c10t.esito == 'ignota').mean())})" if len(c10t) else "")
          + f"; assegnate a un gruppo: {(c10t.esito != 'ignota').sum()}.", ""]

    gg = valid[valid.gruppo_vero.isin(gruppi) & valid["esito"].isin(["corretta", "gruppo sbagliato"])]
    ok, ko = gg[gg.esito == "corretta"], gg[gg.esito == "gruppo sbagliato"]
    ign = valid[valid.esito == "ignota"]
    t += ["CONTROLLO SULLE PROBABILITA'", "",
          f"Probabilita' media del gruppo assegnato: assegnazioni corrette {ok.prob_assegnato.mean():.2f} "
          f"({len(ok)}), assegnazioni sbagliate {ko.prob_assegnato.mean():.2f} ({len(ko)}).",
          f"Nelle assegnazioni sbagliate, probabilita' media del gruppo vero: {ko.prob_gruppo_vero.mean():.2f}; "
          f"il gruppo vero era il secondo piu' probabile nel {pct((ko.secondo_gruppo == ko.gruppo_vero).mean())} dei casi.",
          f"Cellule ignote: {len(ign)}, probabilita' massima media {ign.prob_assegnato.mean():.2f}.",
          "Se le assegnazioni sbagliate hanno probabilita' piu' basse di quelle corrette, il modello",
          "\"sa quando non sa\" e la soglia per l'ignota ha senso.", "",
          "MATRICE DI MIGRAZIONE (righe = gruppo vero, colonne = gruppo assegnato o esito)", "",
          mig.to_string(), "",
          "La stessa matrice in percentuale della riga:", "",
          (mig.div(mig.sum(axis=1).replace(0, np.nan), axis=0) * 100).round(1).to_string()]
    (out / "riepilogo_test.txt").write_text("\n".join(t) + "\n", encoding="utf-8")
    print(f"Risultati salvati in {out}")


if __name__ == "__main__":
    main()