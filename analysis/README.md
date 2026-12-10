# Analisi: dai descrittori ai gruppi

Questa cartella contiene due modi diversi di usare i descrittori delle cellule buone (`results/train/cells_good.csv`) per riconoscere il gruppo di Chula. Li teniamo uno accanto all'altro per confrontarli; se alla fine ne scegliamo uno, l'altro si cancella e resta comunque nella storia di git.

| Cartella | Metodo | Come si legge il risultato |
| --- | --- | --- |
| `range/` | **Metodo dei range** ("semplice"): per ogni gruppo 3 descrittori più l'Area, ciascuno con un intervallo | "gruppo 7 → FDm2 tra a e b, Area tra c e d, …" |
| `logistica/` | **Regressione logistica**: per ogni gruppo un punteggio, somma pesata di tutti i descrittori | una tabella di pesi: quali descrittori spingono verso ogni gruppo |

Ogni cartella contiene lo script, un `METODO.md` che spiega come funziona e la cartella `risultati_training/` con tabelle e grafici.

## Come si lanciano

Dalla cartella principale del progetto. Gli script leggono `results/train/cells_good.csv`, che è già nel repository: non serve far girare la macro.

```
python3 analisi/range/estrai_range_descrittori.py
python3 analisi/logistica/regressione_logistica.py
```

Su Windows: `py` al posto di `python3`. Servono pandas, numpy e matplotlib (`pip install pandas numpy matplotlib`). Ognuno impiega meno di un minuto.

## Confronto sul training

Entrambi gli script misurano efficienza e purezza di ogni gruppo anche **su vetrini mai visti**: le immagini di training sono divise in 5 parti, a blocchi di 5 immagini consecutive (un vetrino sta tutto in una parte); il metodo viene costruito su 4 parti e provato sulla quinta, a turno. È la stima più onesta di cosa aspettarsi dal test, senza toccare il test. Questi sono i numeri dei file `prestazioni_training.txt`, colonne "vetrini nuovi":

| Gruppo | Range: efficienza | Range: purezza | Logistica: efficienza | Logistica: purezza |
| --- | ---: | ---: | ---: | ---: |
| 0 Normale | 36,5% | 63,1% | 41,7% | 88,3% |
| 1 Macrocita | 68,2% | 43,3% | 89,9% | 57,7% |
| 2 Microcita | 56,7% | 25,8% | 76,8% | 36,1% |
| 3 Sferocita | 51,8% | 91,7% | 81,6% | 88,1% |
| 4 Bersaglio | 48,5% | 33,6% | 57,0% | 79,9% |
| 5 Stomatocita | 41,7% | 53,9% | 67,6% | 56,6% |
| 6 Ovalocita | 45,5% | 52,9% | 63,9% | 75,7% |
| 7 Dacriocita | 32,3% | 27,5% | 79,5% | 56,1% |
| 8 Burr cell | 35,4% | 26,9% | 68,9% | 66,3% |
| 9 Schistocita | 62,9% | 35,9% | 66,0% | 60,5% |
| 11 Ipocromia | 30,0% | 15,9% | 70,0% | 51,7% |
| 12 Ellittocita | 44,4% | 62,4% | 84,2% | 74,5% |
| **Media** | **46,2%** | **44,4%** | **70,6%** | **65,9%** |

Cellule ignote: 5,8% con i range, 11,1% con la regressione logistica. F1 medio: 0,43 con i range, 0,66 con la regressione logistica.

- **Efficienza:** delle cellule di un gruppo, quante vengono assegnate al gruppo giusto.
- **Purezza:** delle cellule assegnate a un gruppo, quante lo sono davvero. Dipende anche da quante cellule ci sono di ogni gruppo: nei gruppi piccoli bastano pochi errori dei gruppi grandi per abbassarla.

Questi numeri riguardano solo l'identificazione delle cellule buone. Nel test l'efficienza totale terrà conto anche delle cellule perse o unite dalla segmentazione.

## Prossimo passo

Applicare al test, una volta sola e senza ritocchi, le regole ottenute su tutto il training: `range/risultati_training/descrittori_range_per_classe.csv` per i range, `logistica/risultati_training/modello_logistico.json` per la regressione logistica. Prima serve la macro di test (vedi `roadmap/Piano_di_lavoro.md`).
