# Imaging_RedBloodCells

Progetto di Image Processing (laurea magistrale): riconoscimento dei tipi di globuli rossi negli strisci di sangue del dataset **Chula-RBC-12**.

**Obiettivo:** individuare quali descrittori di dimensione, forma, Fourier e texture distinguono ciascun tipo di globulo rosso, e valutare quanto bene la nostra pipeline (segmentazione in ImageJ + criteri di selezione sui descrittori) li riconosce, usando come verità le etichette del dataset.

## Da dove partire

- **A che punto siamo e cosa resta da fare:** `roadmap/Piano_di_lavoro.md`.
- **Storia delle versioni**, cosa è cambiato e perché: `VERSIONI.md`.
- **Rifare tutto da zero:** le sezioni *Installazione* e *Far girare la macro di training* qui sotto.
- **Cosa fa la macro:** `Macros/README.md`. **Come leggere i risultati:** `results/README.md`.
- **Perché alcune cellule si scartano:** `roadmap/Criteri_di_esclusione.md`.
- **Come si passa dai descrittori ai gruppi, in due modi a confronto:** `analisi/README.md`.

## Cosa c'è già nel repository

**I risultati sono già inclusi**: per guardarli, fare grafici o far girare gli script di `analisi/` non serve scaricare il dataset né far girare la macro.

- `results/train/`: i risultati della macro di training sulle 449 immagini di training (`cells_good.csv`, `cells_discarded.csv`, `cells_all.csv`, `labels.csv`, `summary.csv`, `riepilogo_scarti.txt`);
- `analisi/range/risultati_training/` e `analisi/logistica/risultati_training/`: tabelle, grafici e regole dei due metodi;
- codice, macro, maschera del bastoncino e documenti.

**Non sono nel repository**, perché pesano troppo o si rigenerano:

| Cosa | Come si ottiene |
| --- | --- |
| le immagini del dataset di Chula (180 MB) | si scaricano dal loro GitHub (vedi *Installazione*) |
| la cartella `split/` (immagini divise in training e test) | `python3 split_dataset.py`, pochi secondi |
| le immagini di controllo `qc/` | facendo girare la macro (circa mezz'ora); quelle della v1 sono allegate alla release `v1` |
| i risultati vecchi (`results/Old results/`) | dalle etichette delle versioni precedenti (vedi `VERSIONI.md`) |

**Far girare la macro serve solo** per vedere le immagini di controllo, se si cambia qualcosa nella macro, o per il test (dove servono dataset e `split/`).

## Team

Michele, Rebecca, Anna, Caterina, Tommaso, Sofia, Lisa, Lorenzo, Ivan, Mila.

## Struttura della cartella

```
Imaging_RedBloodCells/
├── README.md                 questo file
├── VERSIONI.md               le versioni del progetto e perché si è passati alla successiva
├── split_dataset.py          divide le immagini in training e test
├── Original Dataset/         dataset di Chula: da scaricare (vedi Installazione), escluso da GitHub
│   └── Chula-RBC-12-Dataset-main/
│       ├── Dataset/          738 immagini .jpg (640x480)
│       └── Label/            un file .txt per immagine: righe "x y classe"
├── split/                    creata da split_dataset.py (non è su GitHub)
│   ├── train/Dataset, train/Label
│   ├── test/Dataset,  test/Label
│   ├── split.csv             per ogni immagine: blocco, training o test, cellule per classe
│   └── report.txt            percentuali di cellule per classe nel training e nel test
├── Macros/
│   ├── rbc_training.ijm      macro ImageJ di training: segmentazione, etichette, descrittori, scarti
│   ├── fiber_mask.png        maschera del "bastoncino", lo sporco fisso sull'ottica (immagini 1–49)
│   ├── make_fiber_mask.py    come è stata ottenuta la maschera (non serve lanciarlo)
│   ├── macro_segmentation.txt  macro di partenza del corso, tenuta solo come riferimento
│   └── README.md             cosa fa la macro, passo per passo
├── analisi/                  dai descrittori ai gruppi, in due modi (vedi analisi/README.md)
│   ├── README.md             confronto tra i due metodi
│   ├── range/                metodo dei range: script, METODO.md, risultati_training/
│   └── logistica/            regressione logistica: script, METODO.md, risultati_training/
├── results/
│   ├── README.md             come leggere i file dei risultati
│   ├── train/                risultati della macro sulle immagini di training
│   ├── test/                 risultati sulle immagini di test
│   └── Old results/          risultati delle versioni precedenti, solo in locale (esclusa da GitHub)
└── roadmap/
    ├── Piano_di_lavoro.md    obiettivi, fasi e prossimi passi
    ├── Criteri_di_esclusione.md   perché si scartano alcune cellule, nel training e nel test
    └── Descrittori_globuli_rossi.md   descrittori scelti e valori attesi per classe
```

## Cosa serve

- **Python 3**, senza librerie esterne. Su Mac, se `python3` non c'è, il Terminale propone di installare gli strumenti per sviluppatori.
- **ImageJ** o **Fiji** aggiornato (Help > Update ImageJ).
- Per gli script di `analisi/`: le librerie Python `pandas`, `numpy` e `matplotlib` (`pip install pandas numpy matplotlib`).
- Solo per rifare la maschera del bastoncino, cosa che non serve: anche `scipy` e `Pillow`.
- Il **dataset Chula-RBC-12** (circa 180 MB), che non è nel repository.

## Installazione

### 1. Scaricare il progetto

```
git clone https://github.com/Tommygriso/Imaging_RedBloodCells.git
```

(oppure, su GitHub, **Code > Download ZIP**).

### 2. Aggiungere il dataset

Scaricare il dataset da <https://github.com/Chula-PIC-Lab/Chula-RBC-12-Dataset> (**Code > Download ZIP**), estrarlo e mettere la cartella estratta **dentro la cartella del progetto**. La posizione consigliata è:

```
Original Dataset/Chula-RBC-12-Dataset-main/
├── Dataset/    738 immagini .jpg
└── Label/      un file .txt per immagine
```

Il nome `Original Dataset` non è richiesto dallo script, ma è quello escluso dal `.gitignore`: con un altro nome il dataset (180 MB) finirebbe su GitHub al primo `git add`. Lo script trova da solo qualsiasi cartella che contenga `Dataset/` e `Label/`, purché stia dentro la cartella del progetto (fino a tre livelli sotto lo script) e ce ne sia una sola. Se il dataset è altrove, si indica con `--dataset`.

### 3. Dividere le immagini in training e test

```
python3 split_dataset.py
```

Su Windows, nel Prompt dei comandi o in PowerShell: `py split_dataset.py` (oppure `python split_dataset.py`).

Lo script si può lanciare da qualunque cartella del Terminale, indicando il suo percorso (su Mac si scrive `python3 ` e si trascina il file nella finestra). Cerca il dataset e crea la cartella `split/` accanto a sé, non nella cartella da cui viene lanciato.

In pochi secondi stampa il percorso del dataset usato e una tabella con le cellule di ogni classe nel training e nel test.

**Come divide le immagini:**

1. Usa solo le immagini con un file di etichette non vuoto (621 su 738; le altre 117 sono scartate).
2. Raggruppa le immagini in **blocchi di 5 consecutive** (1–5, 6–10, …): immagini vicine vengono quasi sempre dallo stesso vetrino, e così uno stesso vetrino non finisce sia nel training sia nel test. Un blocco va tutto da una parte.
3. Cerca la divisione in cui **ogni classe** ha circa il **75% delle sue cellule nel training** e il 25% nel test. Parte da divisioni casuali e sposta un blocco alla volta finché le percentuali migliorano; ogni classe pesa allo stesso modo, così anche le classi rare contano.
4. **Copia** (non sposta) immagini ed etichette in `split/train` e `split/test`. Il dataset originale non viene toccato.

Con il seme predefinito (42) la divisione è sempre la stessa: 449 immagini di training e 172 di test, con ogni classe tra il 73% e il 76% nel training. Lo script scrive anche `split/split.csv` (per ogni immagine: training o test) e `split/report.txt` (la tabella delle percentuali).

**Opzioni:**

| Opzione | Default | Significato |
| --- | --- | --- |
| `--dataset "percorso"` | ricerca automatica | cartella che contiene `Dataset/` e `Label/` |
| `--out "percorso"` | `split/` accanto allo script | cartella di uscita |
| `--train 0.75` | 0.75 | frazione di cellule nel training |
| `--block 5` | 5 | immagini consecutive per blocco |
| `--seed 42` | 42 | seme casuale: stesso seme, stessa divisione |
| `--dry-run` | – | calcola e stampa la divisione senza copiare nulla |

Se esiste già una cartella `split/` con dentro `train` e `test`, lo script si ferma senza sovrascrivere: per rifare la divisione, cancellatela (oppure usate `--out` con un'altra cartella).

## Far girare la macro di training

1. In Fiji (o ImageJ) scegliere **Plugins › Macros › Run…** e selezionare `Macros/rbc_training.ijm`. Lanciata così, la macro trova da sola `Macros/fiber_mask.png`; se invece la si apre nell'editor e la si lancia da lì, può chiedere dove si trova la maschera: basta selezionarla nella cartella `Macros`.
2. Scegliere, nell'ordine, le tre cartelle:
    1. immagini: `split/train/Dataset`
    2. etichette: `split/train/Label`
    3. risultati: `results/train`, vuota (i file vecchi vanno spostati in `results/Old results/`)
3. Per 449 immagini serve circa mezz'ora. Il file `results/train/summary.csv` si aggiorna dopo ogni immagine, quindi mostra a che punto è; alla fine la finestra *Log* scrive "Fatto: 449 immagini…". Per fermarla: cliccare sulla finestra principale di Fiji e premere **Esc**.

Cosa si ottiene, in breve:

- `cells_good.csv`: le cellule da usare per studiare i descrittori, una riga per cellula con la classe di Chula (colonna `class`) e tutti i descrittori;
- `cells_discarded.csv`: le cellule scartate, con il motivo (colonna `motivo`); `cells_all.csv` le contiene tutte;
- `riepilogo_scarti.txt`: quante cellule si scartano e perché, in totale e per gruppo;
- `qc/`: le immagini con i contorni colorati per motivo, per controllare a occhio.

Dettagli sulla macro in `Macros/README.md`, sui file prodotti in `results/README.md`.

### Prossimi passi

Con `results/train/cells_good.csv` si costruiscono le regole per riconoscere i gruppi, in due modi a confronto: vedi `analisi/README.md`. Poi la macro di test e l'applicazione delle regole al test: vedi `roadmap/Piano_di_lavoro.md`.

## Classi di Chula-RBC-12

| Classe | Tipo | Classe | Tipo |
| --- | --- | --- | --- |
| 0 | Normale | 7 | Dacriocita (teardrop) |
| 1 | Macrocita | 8 | Burr cell |
| 2 | Microcita | 9 | Schistocita |
| 3 | Sferocita | 10 | Non categorizzata (esclusa dall'analisi) |
| 4 | Cellula a bersaglio | 11 | Ipocromia |
| 5 | Stomatocita | 12 | Ellittocita |
| 6 | Ovalocita | | |

## Riferimenti

- Dataset: Chula-RBC-12, Chula PIC Lab, licenza MIT – <https://github.com/Chula-PIC-Lab/Chula-RBC-12-Dataset>
- K. Naruenatthanaset, T. H. Chalidabhongse, D. Palasuwan, N. Anantrasirichai, A. Palasuwan, *Red Blood Cell Segmentation with Overlapping Cell Separation and Classification on Imbalanced Dataset*, 2021, arXiv:2012.01321 – <https://arxiv.org/abs/2012.01321>
