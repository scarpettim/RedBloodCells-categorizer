# Macro di training – `rbc_training.ijm` (v2)

Macro ImageJ che, per ogni immagine di una cartella, segmenta tutti i globuli rossi, li collega alle etichette di Chula-RBC-12, calcola per ognuno i descrittori di dimensione, forma, Fourier e texture, e decide quali cellule si usano per studiare i descrittori e quali si scartano, con il motivo. È la base della Fase 1 (training); la macro di test userà la stessa identica segmentazione.

File in questa cartella:

| File | A cosa serve |
| --- | --- |
| `rbc_training.ijm` | la macro |
| `fiber_mask.png` | maschera del "bastoncino", uno sporco fisso sull'ottica nelle immagini 1–49 (bianco = sporco). La macro la legge da sola |
| `make_fiber_mask.py` | come è stata ottenuta la maschera: mediana pixel per pixel delle immagini 1–49, in cui le cellule spariscono e resta solo lo sporco. Non serve lanciarlo |
| `macro_segmentation.txt` | macro di partenza del corso, sul modello dell'articolo di Abbas: non funziona sulle immagini di Chula ed è tenuta solo come riferimento |

## Come si lancia

1. In Fiji (o ImageJ): **Plugins › Macros › Run…** e selezionare `rbc_training.ijm`. Così la macro trova da sola `fiber_mask.png` nella sua stessa cartella; se la si lancia dall'editor, può chiedere dove si trova la maschera.
2. Scegliere, nell'ordine, le tre cartelle richieste:
    1. immagini: `split/train/Dataset`
    2. etichette: `split/train/Label`
    3. risultati: `results/train`, vuota
3. A fine lavoro la finestra **Log** scrive quante immagini ha elaborato e in quanti minuti (circa mezz'ora per le 449 immagini di training).

Per fermarla: cliccare sulla finestra principale di Fiji e premere **Esc**. In quel caso `riepilogo_scarti.txt` non viene scritto, perché si crea solo alla fine.

## Cosa fa, passo per passo (per ogni immagine)

### 1. Pre-elaborazione
- Apre l'immagine e imposta le misure in pixel.
- Separa i canali RGB e tiene solo il **verde**, dove l'emoglobina dà il massimo contrasto con lo sfondo.
- Calcola il picco dell'istogramma (livello dello sfondo): è solo un'informazione salvata in `summary.csv`.
- **Correzione flat-field**: stima l'illuminazione di fondo con la rolling ball (raggio 50 px) e divide l'immagine per questa stima (modello f = i·r). Lo sfondo diventa uniforme, a circa 200.
- Tiene una copia dell'immagine corretta per le misure di intensità.

### 2. Segmentazione
- **Soglia di Otsu**: i pixel più scuri della soglia sono "cellula", gli altri "sfondo".
- **Fill Holes**: riempie il pallore centrale, così ogni cellula è una regione piena.
- Nessuna apertura morfologica: cancellerebbe le code sottili dei dacriociti.
- Calcola l'area mediana degli oggetti dell'immagine (usata solo per i filtri sull'area).

### 3. Separazione delle cellule a contatto
- Gli oggetti con area maggiore di 1,5 volte la mediana sono considerati ammassi.
- Il **watershed** viene applicato solo agli ammassi; le cellule singole non vengono toccate.

### 4. Oggetti finali
- Tiene gli oggetti con area tra 0,15 e 3 volte la mediana (0,15 per non perdere gli schistociti piccoli).
- Marca gli oggetti che toccano il bordo dell'immagine.
- Nelle immagini 1–49 marca gli oggetti che toccano la maschera del bastoncino.

### 5. Collegamento con le etichette di Chula
Legge `Label/N.txt` (righe `x y classe`) e, per ogni etichetta, guarda in quale oggetto cade. Una cellula con una sola etichetta prende quella classe; una cellula con due o più etichette (cellule rimaste unite) ha classe −2; una cellula senza etichette ha classe −1.

**Tolleranza sulla posizione delle etichette.** Alcune etichette di Chula sono cliccate sul bordo della cellula e cadono appena fuori dal contorno segmentato. Se un'etichetta non cade in nessun oggetto, la macro la assegna all'oggetto più vicino entro `SNAP_R` = 5 pixel (circa un quarto del raggio di una cellula) e la marca come `snapped`. Sulle cellule pallide, segmentate come anelli aperti, l'oggetto più vicino può essere un frammento: per questo le cellule snapped si scartano. La tolleranza serve solo a sapere perché quell'etichetta non ha una cellula buona: nel riepilogo risulta "snapped" e non "non trovata".

Le coordinate di Chula sono coerenti con le nostre: le etichette trovate cadono in media a un quarto di raggio dal centro della cellula, con uno spostamento sistematico di circa 2 pixel verso l'alto, trascurabile.

### 6. Motivo di scarto
Ogni cellula riceve una colonna 0/1 per ciascun problema e, nella colonna `motivo`, il primo di quest'ordine (vuoto se non ne ha nessuno: cellula buona):

| Motivo | Quando | Perché si scarta nel training |
| --- | --- | --- |
| `senza_etichetta` | nessun punto di Chula nella cellula | non sappiamo che cellula sia (Chula non ha etichettato tutte le cellule; ci sono anche piastrine, detriti, frammenti) |
| `classe_10` | classe 10, "uncategorised" | non è un gruppo con una forma comune: soprattutto cellule sovrapposte, piegate o irregolari |
| `unite` | due o più etichette nella stessa cellula | il contorno contiene più cellule: i descrittori non sono di nessuna delle due |
| `bordo` | tocca il bordo dell'immagine | il contorno è tagliato: i descrittori di forma sono falsati |
| `bastoncino` | tocca la maschera del bastoncino (immagini 1–49) | lo sporco si somma alla cellula e ne cambia contorno e intensità |
| `snapped` | etichetta assegnata con la tolleranza | la cellula può essere un frammento |

Nel test si escluderanno solo `bordo` e `bastoncino`: le cellule unite e le etichette non trovate conteranno come errori della pipeline. La spiegazione completa è in `roadmap/Criteri_di_esclusione.md`.

### 7. Descrittori (per tutte le cellule, anche quelle scartate)
Definizioni del corso (Lezione 15). Le misure di intensità sono fatte sul canale verde corretto, dentro il contorno della cellula. Anche le cellule sul bordo hanno i descrittori, calcolati sul contorno tagliato: servono a mostrare perché si scartano.

| Gruppo | Descrittore | Definizione |
| --- | --- | --- |
| Dimensione | Area | numero di pixel |
| | Perimeter | lunghezza del contorno (px) |
| | EquivDiam | √(4·Area/π) |
| | Feret, MinFeret | diametro massimo e minimo |
| Forma | Formfactor | 4π·Area / Perimeter² |
| | Roundness | 4·Area / (π·Feret²) |
| | AspectRatio | Feret / MinFeret |
| | Convexity | perimetro dell'involucro convesso / Perimeter (valori appena sopra 1 sono un effetto del modo in cui ImageJ misura il perimetro) |
| | Solidity | Area / area dell'involucro convesso |
| | Compactness | √(4·Area/π) / Feret |
| Intensità e texture | Mean, StdDev | media e deviazione standard dei livelli di grigio |
| | Skew | asimmetria dell'istogramma (μ₃/σ³) |
| | Roughness | 1 − 1/(1 + σ²), con σ² normalizzata a (L−1)² |
| | Uniformity | Σ p(z)² |
| | Entropy | −Σ p(z) log₂ p(z) |
| | CenterRatio | intensità media della metà centrale / intensità media della cellula |
| Fourier | FDp2…FDp8, FDm1…FDm8 | \|a(u)\| / \|a(1)\| per u = 2…8 e u = −1…−8 |
| | FDdev | √(somma dei quadrati di tutti i \|a(u)\|/\|a(1)\|, u ≠ 0, 1): 0 per un cerchio |

Descrittori di Fourier: il contorno viene ricampionato a passo di circa 1 px e trattato come s(k) = x(k) + i·y(k). Si esclude a(0) (invarianza alla traslazione), si prendono i moduli (rotazione e punto di partenza) e si divide per |a(1)| (scala). Se il contorno è percorso al contrario (|a(−1)| > |a(1)|) si scambiano u e −u.

### 8. File scritti
Le righe delle cellule vanno in `cells_all.csv` e, a seconda del motivo, in `cells_good.csv` o in `cells_discarded.csv`; le etichette in `labels.csv`; una riga per immagine in `summary.csv`. L'immagine originale con i contorni colorati per motivo va in `qc/`. Alla fine la macro scrive `riepilogo_scarti.txt`. Colonne e colori sono spiegati in `results/README.md`.

## Parametri (in cima alla macro)

| Parametro | Valore | Significato |
| --- | --- | --- |
| `ROLLING` | 50 | raggio della rolling ball (px), maggiore del raggio di una cellula |
| `MIN_OBJ` | 200 | area minima (px) degli oggetti usati per la mediana |
| `CLUMP_K` | 1,5 | soglia per considerare un oggetto un ammasso (× mediana) |
| `AMIN_K`, `AMAX_K` | 0,15 – 3 | intervallo di area accettato (× mediana) |
| `N_HARM` | 8 | armoniche di Fourier calcolate (u = −8…8) |
| `CENTER_SCALE` | 0,5 | dimensione della regione centrale per CenterRatio |
| `SNAP_R` | 5 | tolleranza (px) per assegnare un'etichetta che cade appena fuori da un oggetto (0 = nessuna tolleranza) |
| `FIBER_FIRST`, `FIBER_LAST` | 1 – 49 | immagini in cui si applica la maschera del bastoncino (numero nel nome del file) |
| `SAVE_QC` | true | salva le immagini di controllo |

## Limiti noti
- Alcune cellule a bersaglio e ipocromiche molto chiare vengono segmentate come anelli aperti o in frammenti.
- La punta della coda dei dacriociti, più chiara del corpo, può finire sopra la soglia e venire persa.
- Se una cellula tocca un'altra, può finire tra gli ammassi e il watershed può tagliarla.
- Due cellule unite in un solo contorno con una sola etichetta non si riconoscono dalle etichette: restano tra le buone (o tra le senza etichetta).
- Oggetti che non sono globuli rossi (globuli bianchi, piastrine, detriti, barre di scala) vengono segmentati, ma non hanno etichetta e restano fuori dall'analisi.
