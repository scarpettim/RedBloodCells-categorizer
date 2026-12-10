#!/usr/bin/env python3
"""
Divide il dataset Chula-RBC-12 in training (~75%) e test (~25%),
cercando di avere circa il 75% delle cellule di OGNI classe nel training.

Regole:
- si usano solo le immagini che hanno un file di etichette non vuoto;
- la divisione e' per immagine (tutte le cellule di un'immagine vanno nella stessa cartella);
- le immagini vengono spostate a blocchi di BLOCK immagini consecutive (default 5),
  perche' immagini vicine vengono quasi sempre dallo stesso vetrino.

Le immagini originali NON vengono toccate: lo script le COPIA in
(<out> e' la cartella split/ accanto a questo file, se non si usa --out):
    <out>/train/Dataset   <out>/train/Label
    <out>/test/Dataset    <out>/test/Label
Scrive anche:
    <out>/split.csv    una riga per immagine: blocco, insieme, cellule per classe
    <out>/report.txt   cellule per classe nel training e nel test

Uso (da terminale, nella cartella dove si trova questo file):
    python3 split_dataset.py
Opzioni principali:
    --dataset  cartella che contiene Dataset/ e Label/ (default: la cerca da solo
               nelle sottocartelle, es. ./Original Dataset/Chula-RBC-12-Dataset-main)
    --out      cartella di uscita                      (default: ./split)
    --train    frazione di training                    (default: 0.75)
    --block    immagini consecutive per blocco         (default: 5)
    --seed     seme casuale, per avere sempre la stessa divisione (default: 42)
    --dry-run  calcola e stampa la divisione senza copiare i file

Serve solo Python 3, nessuna libreria esterna.
"""
import argparse
import csv
import os
import random
import shutil
import sys

CLASS_NAMES = {
    0: "Normal", 1: "Macrocyte", 2: "Microcyte", 3: "Spherocyte", 4: "Target cell",
    5: "Stomatocyte", 6: "Ovalocyte", 7: "Teardrop", 8: "Burr cell", 9: "Schistocyte",
    10: "Uncategorised", 11: "Hypochromia", 12: "Elliptocyte",
}
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def read_labels(path):
    """Conta le cellule per classe in un file di etichette (righe 'x y classe')."""
    counts = {}
    with open(path) as f:
        for line in f:
            tok = line.split()
            if len(tok) < 3:
                continue
            try:
                c = int(tok[2])
            except ValueError:
                continue
            counts[c] = counts.get(c, 0) + 1
    return counts


def load_images(dataset_dir):
    img_dir = os.path.join(dataset_dir, "Dataset")
    lab_dir = os.path.join(dataset_dir, "Label")
    if not os.path.isdir(img_dir) or not os.path.isdir(lab_dir):
        sys.exit(f"Non trovo le cartelle Dataset/ e Label/ dentro: {dataset_dir}")
    images = []
    skipped = 0
    for name in os.listdir(img_dir):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in IMG_EXT or not stem.isdigit():
            continue
        lab = os.path.join(lab_dir, stem + ".txt")
        if not os.path.exists(lab):
            skipped += 1
            continue
        counts = read_labels(lab)
        if not counts:
            skipped += 1
            continue
        images.append({"id": int(stem), "img": os.path.join(img_dir, name),
                       "lab": lab, "counts": counts})
    images.sort(key=lambda d: d["id"])
    return images, skipped


def make_blocks(images, block):
    blocks = {}
    for im in images:
        b = (im["id"] - 1) // block
        blocks.setdefault(b, []).append(im)
    out = []
    for b in sorted(blocks):
        counts = {}
        for im in blocks[b]:
            for c, n in im["counts"].items():
                counts[c] = counts.get(c, 0) + n
        out.append({"block": b, "images": blocks[b], "counts": counts})
    return out


def split_blocks(blocks, classes, total, frac, seed, restarts=200):
    """Ricerca locale: parte da divisioni casuali e sposta un blocco alla volta
    finche' la frazione di training di ogni classe non si avvicina piu' a `frac`."""
    rng = random.Random(seed)
    n = len(blocks)

    def cost(train_counts):
        # ogni classe pesa allo stesso modo, cosi' anche le classi rare contano
        return sum((train_counts[c] / total[c] - frac) ** 2 for c in classes)

    best_cost, best_assign = None, None
    for _ in range(restarts):
        assign = [rng.random() < frac for _ in range(n)]
        tc = {c: 0 for c in classes}
        for i, b in enumerate(blocks):
            if assign[i]:
                for c, k in b["counts"].items():
                    tc[c] += k
        cur = cost(tc)
        improved = True
        while improved:
            improved = False
            for i in rng.sample(range(n), n):
                sign = -1 if assign[i] else 1
                for c, k in blocks[i]["counts"].items():
                    tc[c] += sign * k
                new = cost(tc)
                if new < cur - 1e-12:
                    assign[i] = not assign[i]
                    cur = new
                    improved = True
                else:
                    for c, k in blocks[i]["counts"].items():
                        tc[c] -= sign * k
        if best_cost is None or cur < best_cost:
            best_cost, best_assign = cur, assign[:]
    return best_assign


def find_dataset(root, max_depth=3):
    """Cerca, sotto `root`, una cartella che contenga sia Dataset/ sia Label/.
    Salta la cartella di uscita 'split' per non trovare una copia gia' divisa."""
    found = []
    root_depth = root.rstrip(os.sep).count(os.sep)
    for d, subdirs, _ in os.walk(root, followlinks=True):
        depth = d.count(os.sep) - root_depth
        subdirs[:] = [s for s in subdirs if not s.startswith(".") and s != "split"]
        if depth >= max_depth:
            subdirs[:] = []
        if os.path.isdir(os.path.join(d, "Dataset")) and os.path.isdir(os.path.join(d, "Label")):
            found.append(d)
            subdirs[:] = []
    if not found:
        sys.exit(f"Non trovo nessuna cartella con Dataset/ e Label/ sotto {root}. "
                 f"Indicala con --dataset \"percorso\".")
    if len(found) > 1:
        sys.exit("Ho trovato piu' cartelle con Dataset/ e Label/:\n  " + "\n  ".join(found) +
                 "\nIndica quella giusta con --dataset \"percorso\".")
    return found[0]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Divisione training/test di Chula-RBC-12")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--out", default=os.path.join(here, "split"))
    ap.add_argument("--train", type=float, default=0.75)
    ap.add_argument("--block", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.dataset is None:
        a.dataset = find_dataset(here)
    print(f"Dataset: {a.dataset}")
    images, skipped = load_images(a.dataset)
    if not images:
        sys.exit("Nessuna immagine con etichette trovata.")
    blocks = make_blocks(images, a.block)
    total = {}
    for im in images:
        for c, n in im["counts"].items():
            total[c] = total.get(c, 0) + n
    classes = sorted(total)

    assign = split_blocks(blocks, classes, total, a.train, a.seed)

    train_c = {c: 0 for c in classes}
    n_img = {"train": 0, "test": 0}
    rows = []
    for b, is_train in zip(blocks, assign):
        s = "train" if is_train else "test"
        for im in b["images"]:
            n_img[s] += 1
            if is_train:
                for c, n in im["counts"].items():
                    train_c[c] += n
            rows.append([im["id"], b["block"], s] + [im["counts"].get(c, 0) for c in classes])

    lines = [
        f"Immagini con etichette: {len(images)} (scartate senza etichette: {skipped})",
        f"Blocchi da {a.block} immagini: {len(blocks)}   seme: {a.seed}",
        f"Immagini nel training: {n_img['train']}   nel test: {n_img['test']}",
        "",
        f"{'classe':<16}{'totale':>8}{'training':>10}{'test':>8}{'% training':>12}",
    ]
    for c in classes:
        tr = train_c[c]
        lines.append(f"{str(c) + ' ' + CLASS_NAMES.get(c, '?'):<16}{total[c]:>8}{tr:>10}"
                     f"{total[c] - tr:>8}{100 * tr / total[c]:>11.1f}%")
    tot_all = sum(total.values())
    tr_all = sum(train_c.values())
    lines.append(f"{'TOTALE':<16}{tot_all:>8}{tr_all:>10}{tot_all - tr_all:>8}{100 * tr_all / tot_all:>11.1f}%")
    report = "\n".join(lines)
    print(report)

    if a.dry_run:
        print("\n--dry-run: nessun file copiato.")
        return

    # ci si ferma solo se le cartelle delle immagini esistono gia'
    # (se ci sono gia' split.csv e report.txt, vengono riscritti)
    existing = [s for s in ("train", "test") if os.path.exists(os.path.join(a.out, s))]
    if existing:
        sys.exit(f"\nIn {a.out} esistono gia' le cartelle {', '.join(existing)}: "
                 f"cancellale per rifare la divisione, oppure scegli un'altra cartella con --out.")
    for s in ("train", "test"):
        os.makedirs(os.path.join(a.out, s, "Dataset"), exist_ok=True)
        os.makedirs(os.path.join(a.out, s, "Label"), exist_ok=True)
    for b, is_train in zip(blocks, assign):
        s = "train" if is_train else "test"
        for im in b["images"]:
            shutil.copy2(im["img"], os.path.join(a.out, s, "Dataset"))
            shutil.copy2(im["lab"], os.path.join(a.out, s, "Label"))

    with open(os.path.join(a.out, "split.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "block", "set"] + [f"class_{c}" for c in classes])
        w.writerows(sorted(rows))
    with open(os.path.join(a.out, "report.txt"), "w") as f:
        f.write(report + "\n")
    print(f"\nFatto. File copiati in: {a.out}")


if __name__ == "__main__":
    main()
