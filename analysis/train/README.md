# Regressione logistica

Per ogni gruppo si calcola un punteggio come somma pesata di **tutti** i descrittori. I punteggi dei 12 gruppi si trasformano in probabilità, e la cellula va al gruppo più probabile. Se nessun gruppo è abbastanza probabile, la cellula è ignota. Il risultato si legge come una tabella di pesi: per ogni gruppo, quali descrittori spingono verso quel gruppo e quali lo allontanano.

- Script: `analisi/logistica/regressione_logistica.py` (serve solo pandas, numpy e matplotlib)
- Risultati sul training: `analisi/logistica/risultati_training/`
- Dati usati: `results/train/cells_good.csv`, cioè solo le cellule buone (vedi `roadmap/Criteri_di_esclusione.md`)

## Come funziona

**1. Descrittori sulla stessa scala.** I descrittori hanno unità molto diverse (l'Area vale centinaia di pixel, la Convexity è vicina a 1). Ognuno viene standardizzato: z = (valore − media) / deviazione standard, con media e deviazione standard calcolate sul training. Si usano gli stessi 30 descrittori del metodo dei range.

**2. Un punteggio per gruppo.**

punteggio del gruppo c = b_c + w_c,1 · z_1 + w_c,2 · z_2 + … + w_c,30 · z_30

Ogni gruppo ha i suoi 30 pesi w e una costante b.

**3. Dai punteggi alle probabilità.** La funzione softmax trasforma i 12 punteggi in probabilità positive che sommano a 1:

p_c = exp(punteggio_c) / Σ_k exp(punteggio_k)

Più un punteggio è alto rispetto agli altri, più la probabilità di quel gruppo è vicina a 1.

**4. Assegnazione.** La cellula va al gruppo con la probabilità più alta. Se la probabilità più alta è sotto una soglia, la cellula è **ignota**, come nel metodo dei range.

## Come si imparano i pesi

I pesi sono scelti in modo che, sulle cellule di training, la probabilità assegnata al gruppo giusto sia la più alta possibile. Si minimizza l'entropia incrociata, cioè la media di −log(probabilità del gruppo giusto). Due accorgimenti:

- **ogni gruppo pesa allo stesso modo:** le cellule dei gruppi piccoli contano di più, così il modello non si limita a dare ragione alle cellule normali, che sono molte di più;
- **penalità sui pesi (L2):** si aggiunge una piccola penalità proporzionale alla somma dei quadrati dei pesi, che impedisce pesi enormi e rende il modello più stabile.

La ricerca dei pesi è una discesa del gradiente: si parte da pesi nulli e si correggono a piccoli passi nella direzione che riduce l'errore (3000 passi, metodo Adam).

## Come si sceglie la soglia per l'"ignota"

Una soglia alta lascia più cellule ignote: la purezza sale, l'efficienza scende. Lo script prova le soglie 0; 0,3; 0,4; 0,5; 0,6 e 0,7, e tiene quella con l'F1 medio più alto sul training, come per l'ampiezza dei range. Il confronto è in `scelta_soglia.txt`.

## Come si leggono i pesi

Il peso standardizzato w_c,d dice di quanto sale il punteggio del gruppo c se il descrittore d sale di una deviazione standard:

- **positivo:** valori alti del descrittore spingono verso il gruppo (per esempio Area per i macrociti);
- **negativo:** valori alti allontanano dal gruppo (per esempio Area per i microciti);
- **vicino a 0:** il descrittore conta poco per quel gruppo.

`descrittori_per_gruppo.txt` riporta per ogni gruppo i 4 descrittori con il peso più forte: è la risposta di questo metodo alla domanda "quali descrittori identificano ogni gruppo". La tabella completa è in `pesi_per_gruppo.csv`, e c'è anche una mappa a colori.

Attenzione: tra descrittori molto correlati (per esempio StdDev e Roughness, o Roundness e Compactness) il peso si divide in modo quasi arbitrario. Vanno letti insieme, non uno alla volta.

## Come si valuta

Come per il metodo dei range, in `prestazioni_training.txt`:

- **sul training:** modello costruito e giudicato sulle stesse cellule, quindi ottimista;
- **su vetrini mai visti:** le immagini di training sono divise in 5 parti, a blocchi di 5 immagini consecutive. Si rifà tutto (standardizzazione, pesi, soglia) su 4 parti e lo si prova sulla quinta, a turno. È la stima di cosa aspettarsi dal test.

Il test vero si usa una volta sola, alla fine, con il modello ottenuto su tutto il training: `modello_logistico.json` contiene medie, deviazioni standard, pesi, costanti e soglia, cioè tutto quello che serve per applicarlo.

## File prodotti

| File | Contenuto |
| --- | --- |
| `modello_logistico.json` | il modello da applicare al test |
| `descrittori_per_gruppo.txt` | per ogni gruppo i descrittori con i pesi più forti |
| `pesi_per_gruppo.csv`, `pesi_per_gruppo.png` | tutti i pesi, in tabella e in mappa a colori |
| `scelta_soglia.txt` | confronto tra le soglie per l'ignota |
| `prestazioni_training.txt` | efficienza e purezza per gruppo (training e vetrini mai visti) e matrice di migrazione |
| `matrice_migrazione_training.png` | in che gruppo finiscono le cellule di ogni gruppo vero |

## Pregi e limiti

- **Pregi:** usa tutti i descrittori insieme, quindi distingue anche gruppi che differiscono per una combinazione di caratteristiche; classifica molto meglio del metodo dei range; resta spiegabile con una tabella di pesi; dà una probabilità, quindi può dichiarare una cellula ignota.
- **Limiti:** la regola non si scrive come "descrittore tra a e b", ma come somma pesata; i pesi dei descrittori correlati sono difficili da interpretare uno per uno; i confini tra i gruppi sono dritti (lineari), quindi metodi più complessi possono fare ancora un po' meglio.

Per il confronto con il metodo semplice vedi `analisi/range/METODO.md`.
