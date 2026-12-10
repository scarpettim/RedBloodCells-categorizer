"""
Ricrea Macros/fiber_mask.png, la maschera del "bastoncino": uno sporco fisso
sull'ottica del microscopio che compare nelle immagini 1-49 di Chula-RBC-12.

Non serve farlo girare: la maschera e' gia' nella cartella Macros. Lo script
c'e' per mostrare come e' stata ottenuta e per poterla rifare.

Idea: lo sporco sta sempre nello stesso punto, le cellule no. Facendo la
mediana pixel per pixel delle immagini 1-49 (canale verde, normalizzato al
picco dello sfondo) le cellule spariscono e resta solo lo sporco.
Passi:
  1. mediana delle 49 immagini;
  2. divisione per un filtro mediano largo (41 px), per togliere le
     variazioni lente di illuminazione;
  3. soglia a 0.88: pixel almeno del 12% piu' scuri dei dintorni;
  4. si tengono solo gli oggetti lunghi (estensione > 120 px);
  5. chiusura (4 iterazioni), riempimento dei buchi, dilatazione di 2 px.

Richiede: numpy, scipy, Pillow  (pip install numpy scipy pillow)
Uso:      python3 make_fiber_mask.py --dataset "<cartella con Dataset/1.jpg ...>"
"""
import argparse
import os

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

FIRST, LAST = 1, 49
THRESH = 0.88
MIN_EXTENT = 120


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dataset", required=True,
                    help="cartella del dataset di Chula (quella che contiene Dataset/)")
    ap.add_argument("--out", default=os.path.join(here, "fiber_mask.png"))
    a = ap.parse_args()

    stack = []
    for n in range(FIRST, LAST + 1):
        g = np.asarray(Image.open(os.path.join(a.dataset, "Dataset", f"{n}.jpg")))[..., 1].astype(float)
        hist = np.bincount(g.astype(int).ravel(), minlength=256)
        peak = hist[1:].argmax() + 1                     # picco dello sfondo
        stack.append(g / peak)
    med = np.median(np.array(stack), axis=0)

    ratio = med / ndi.median_filter(med, size=41)
    lab, n = ndi.label(ratio < THRESH)
    keep = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if np.hypot(np.ptp(xs), np.ptp(ys)) > MIN_EXTENT:
            keep.append(i)
    mask = np.isin(lab, keep)
    mask = ndi.binary_closing(mask, iterations=4)
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_dilation(mask, iterations=2)

    Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(a.out)
    ys, xs = np.where(mask)
    print(f"Maschera salvata in {a.out}: {mask.sum()} pixel, "
          f"x {xs.min()}-{xs.max()}, y {ys.min()}-{ys.max()}")


if __name__ == "__main__":
    main()
