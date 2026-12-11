// =====================================================================
//  MACRO DI TRAINING v2 - Chula-RBC-12
//  Per ogni immagine: segmenta tutte le cellule, collega le etichette di
//  Chula, calcola per ogni cellula i descrittori di dimensione, forma,
//  Fourier e texture (definizioni del corso, Lezione 15) e decide quali
//  cellule si usano per studiare i descrittori e quali si scartano.
//
//  Pipeline (la macro di test dovra' usare la stessa identica segmentazione):
//   1. canale verde + correzione flat-field (f = i*r): sfondo ~ 200
//   2. soglia di Otsu, riempimento del pallore centrale (nessuna apertura:
//      cancellerebbe le code dei dacriociti)
//   3. watershed SOLO sugli ammassi (area > CLUMP_K * mediana)
//   4. oggetti con area tra AMIN_K e AMAX_K volte la mediana
//   5. collegamento con Label/N.txt, descrittori per TUTTE le cellule
//      (anche quelle sul bordo) e motivo di scarto
//
//  Motivi di scarto (se ce n'e' piu' d'uno, in "motivo" va il primo di quest'ordine):
//   senza_etichetta  nessun punto di Chula nella cellula
//   classe_10        etichettata "uncategorised" (non e' un gruppo con una forma comune)
//   unite            due o piu' etichette nella stessa cellula (cellule unite)
//   bordo            la cellula tocca il bordo dell'immagine (contorno tagliato)
//   bastoncino       la cellula tocca lo sporco fisso sull'ottica (immagini 1-49)
//   snapped          l'etichetta e' stata assegnata con la tolleranza di SNAP_R pixel
//
//  Input:  cartella immagini (es. split/train/Dataset)
//          cartella etichette (es. split/train/Label)
//          Macros/fiber_mask.png (cercata accanto alla macro, altrimenti la chiede)
//  Output: cells_all.csv        tutte le cellule segmentate
//          cells_good.csv       solo le cellule buone (motivo vuoto): quelle da studiare
//          cells_discarded.csv  solo le cellule scartate
//          labels.csv           una riga per etichetta di Chula, con esito e motivo
//          summary.csv          una riga per immagine
//          riepilogo_scarti.txt quante cellule si scartano e perche', in totale e per gruppo
//          qc/N_qc.jpg          contorni colorati per motivo (vedi results/README.md)
// =====================================================================

// ---------- Parametri ----------
var ROLLING      = 50;    // raggio rolling ball (px) per stimare l'illuminazione
var MIN_OBJ      = 200;   // area minima (px) degli oggetti usati per stimare la mediana
var CLUMP_K      = 1.5;   // area > CLUMP_K * mediana -> ammasso -> watershed
var AMIN_K       = 0.15;  // area accettata da AMIN_K * mediana (0.15 tiene gli schistociti piccoli)
var AMAX_K       = 3.0;   // ... ad AMAX_K * mediana
var N_HARM       = 8;     // armoniche di Fourier: u = -N_HARM..N_HARM
var CENTER_SCALE = 0.5;   // regione centrale per CenterRatio: selezione scalata di questo fattore
var SNAP_R       = 5;     // tolleranza (px): un'etichetta fuori da ogni oggetto viene assegnata
                          // all'oggetto piu' vicino entro questa distanza (la cellula e' poi scartata)
var FIBER_FIRST  = 1;     // immagini in cui c'e' il bastoncino: da FIBER_FIRST ...
var FIBER_LAST   = 49;    // ... a FIBER_LAST (numero nel nome del file)
var SAVE_QC      = true;  // salva le immagini di controllo

var outDir = "";
var labDir = "";
var fiberPath = "";

// motivi: 0 = buona, 1..6 = motivi di scarto nell'ordine di priorita'
var MOT;
var QC_COL;
var CLASS_NAMES;
// contatori per il riepilogo
var segFirst;   // [7]      cellule segmentate per primo motivo (0 = buone)
var segFlag;    // [7]      cellule segmentate con ciascun problema, anche insieme ad altri
var labCnt;     // [13*8]   etichette per gruppo: buona, non_trovata, classe_10, unite,
                //          bordo, bastoncino, snapped, totale
var nImgFiber = 0;

MOT    = newArray("", "senza_etichetta", "classe_10", "unite", "bordo", "bastoncino", "snapped");
QC_COL = newArray("green", "yellow", "white", "magenta", "blue", "cyan", "orange");
CLASS_NAMES = newArray("Normale", "Macrocita", "Microcita", "Sferocita", "Bersaglio",
                       "Stomatocita", "Ovalocita", "Dacriocita", "Burr cell", "Schistocita",
                       "Non categorizzata", "Ipocromia", "Ellittocita");
segFirst = newArray(7);
segFlag  = newArray(7);
labCnt   = newArray(13 * 8);

// ---------- Cartelle ----------
var hasLabels = false;
arg = getArgument();
if (arg != "") {                       // "immagini|risultati" (produzione) oppure "immagini|etichette|risultati" (test)
    a = split(arg, "|");
    if (a.length == 2) { inDir = a[0]; labDir = "";   outDir = a[1]; }
    else               { inDir = a[0]; labDir = a[1]; outDir = a[2]; }
} else {
    selDir = getDirectory("1/2 - Cartella immagini (o cartella contenitore con Dataset/ e Label/)");
    outDir = getDirectory("2/2 - Cartella dove salvare i risultati");

    // 1. Individua la cartella delle immagini
    if (File.isDirectory(selDir + "Dataset")) {
        inDir = selDir + "Dataset" + File.separator;
    } else {
        inDir = selDir;
    }

    // 2. Cerca Label/ automaticamente; se non c'e', chiede all'utente
    if (File.isDirectory(selDir + "Label")) {
        labDir = selDir + "Label" + File.separator;
    } else if (getBoolean("Cartella 'Label/' non trovata in automatico.\nHai una cartella con le etichette (con un altro nome) per la validazione?\n- Si': modalita' Testing/Training\n- No: modalita' Produzione (solo segmentazione e descrittori)")) {
        labDir = getDirectory("3/3 - Seleziona la cartella con le etichette");
    }
}
if (labDir != "" && File.exists(labDir)) hasLabels = true;

mp = getInfo("macro.filepath");
if (mp != "" && mp != "null") {
    cand = File.getDirectory(mp) + "fiber_mask.png";
    if (File.exists(cand)) fiberPath = cand;
}
if (fiberPath == "")
    fiberPath = File.openDialog("Seleziona Macros/fiber_mask.png (maschera del bastoncino)");
if (SAVE_QC) File.makeDirectory(outDir + "qc");

setBatchMode(true);
setOption("BlackBackground", true);
run("Conversions...", "scale");
run("Set Measurements...", "area mean standard min centroid perimeter shape feret's skewness redirect=None decimal=4");
run("Colors...", "foreground=white background=black selection=yellow");
run("Options...", "iterations=1 count=1 black");
roiManager("reset");

hdr = "image,cell,class,motivo,senza_etichetta,classe_10,unite,bordo,bastoncino,snapped," +
      "X,Y,Area,Perimeter,EquivDiam,Feret,MinFeret," +
      "Formfactor,Roundness,AspectRatio,Convexity,Solidity,Compactness," +
      "Mean,StdDev,Skew,Roughness,Uniformity,Entropy,CenterRatio,FDdev";
for (u = 2; u <= N_HARM; u++) hdr = hdr + ",FDp" + u;
for (u = 1; u <= N_HARM; u++) hdr = hdr + ",FDm" + u;
File.saveString(hdr + "\n", outDir + "cells_all.csv");
if (hasLabels) {
    File.saveString(hdr + "\n", outDir + "cells_good.csv");
    File.saveString(hdr + "\n", outDir + "cells_discarded.csv");
    File.saveString("image,x,y,class,outcome,motivo,cell,snapped\n", outDir + "labels.csv");
}
summaryText = "image,bg_peak_green,otsu_threshold,median_area_px,n_cells,n_good,n_discarded," +
              "n_cells_edge,n_cells_fiber,fiber_image,n_labels,n_found,n_merged,n_edge,n_not_found\n";

list = getFileList(inDir);
nDone = 0;
t0 = getTime();
for (f = 0; f < list.length; f++) {
    name = list[f];
    lname = toLowerCase(name);
    if (!(endsWith(lname, ".jpg") || endsWith(lname, ".jpeg") || endsWith(lname, ".png") || endsWith(lname, ".bmp") || endsWith(lname, ".tif")))
        continue;
    base = substring(name, 0, lastIndexOf(name, "."));
    line = processImage(inDir, name, base);
    if (line != "") {
        summaryText = summaryText + line + "\n";
        nDone++;
        File.saveString(summaryText, outDir + "summary.csv");
    }
    showProgress(f + 1, list.length);
}
File.saveString(summaryText, outDir + "summary.csv");
if (hasLabels) File.saveString(makeReport(nDone, inDir), outDir + "riepilogo_scarti.txt");
setBatchMode(false);
print("Fatto: " + nDone + " immagini in " + d2s((getTime() - t0) / 60000, 1) + " minuti. Risultati in " + outDir);


// =====================================================================
function processImage(dir, name, base) {
    open(dir + name);
    orig = getTitle();
    if (bitDepth() != 24) { print("Saltata (non RGB): " + name); close(); return ""; }
    run("Set Scale...", "distance=0 known=0 unit=pixel");
    w = getWidth(); h = getHeight();

    // ---- 1) canale verde + flat-field ----
    run("Split Channels");
    selectImage(orig + " (red)");  close();
    selectImage(orig + " (blue)"); close();
    selectImage(orig + " (green)"); rename("green");
    getHistogram(values, counts, 256);
    peak = 0;
    for (i = 1; i < 256; i++) if (counts[i] > counts[peak]) peak = i;

    run("Duplicate...", "title=bg");
    run("Subtract Background...", "rolling=" + ROLLING + " light create");
    imageCalculator("Divide create 32-bit", "green", "bg");
    rename("flat");
    run("Multiply...", "value=200");
    setMinAndMax(0, 255);
    run("8-bit");
    selectImage("bg");    close();
    selectImage("green"); close();
    selectImage("flat");
    run("Duplicate...", "title=intens");   // copia per le misure di intensita'

    // ---- 2) segmentazione ----
    selectImage("flat");
    setAutoThreshold("Otsu");               // senza "dark": oggetti scuri su sfondo chiaro
    getThreshold(lower, upper);
    run("Convert to Mask");
    rename("mask");
    run("Fill Holes");

    run("Clear Results");
    run("Analyze Particles...", "size=" + MIN_OBJ + "-Infinity display clear");
    n = nResults;
    if (n == 0) { run("Close All"); return base + "," + peak + "," + upper + ",0,0,0,0,0,0,0,0,0,0,0,0"; }
    areas = newArray(n);
    for (i = 0; i < n; i++) areas[i] = getResult("Area", i);
    Array.sort(areas);
    amed = areas[floor(n / 2)];

    // ---- 3) watershed solo sugli ammassi ----
    roiManager("reset");
    selectImage("mask");
    run("Analyze Particles...", "size=" + d2s(CLUMP_K * amed, 0) + "-Infinity add");
    newImage("clumps", "8-bit black", w, h, 1);
    if (roiManager("count") > 0) { roiManager("deselect"); roiManager("Fill"); }
    run("Select None");
    imageCalculator("Subtract create", "mask", "clumps");
    rename("singles");
    selectImage("clumps");
    run("Watershed");
    imageCalculator("OR create", "singles", "clumps");
    rename("final");

    // ---- 4) oggetti finali (compresi quelli sul bordo) ----
    roiManager("reset");
    run("Clear Results");
    selectImage("final");
    run("Analyze Particles...", "size=" + d2s(AMIN_K * amed, 0) + "-" + d2s(AMAX_K * amed, 0) + " add");
    nAll = roiManager("count");
    isEdge = newArray(nAll);
    newImage("cellmap", "16-bit black", w, h, 1);
    for (i = 0; i < nAll; i++) {
        roiManager("select", i);
        getSelectionBounds(bx, by, bw, bh);
        if (bx <= 0 || by <= 0 || bx + bw >= w || by + bh >= h) isEdge[i] = 1;
        setColor(i + 1);
        fill();
    }
    run("Select None");

    // ---- 4b) bastoncino: cellule che toccano la maschera (solo immagini FIBER_FIRST..FIBER_LAST) ----
    onFiber = newArray(nAll);
    fiberImg = 0;
    num = parseInt(base);
    if (!isNaN(num) && num >= FIBER_FIRST && num <= FIBER_LAST) {
        if (fiberPath != "" && File.exists(fiberPath)) {
            open(fiberPath);
            rename("fmask");
            if (getWidth() == w && getHeight() == h) {
                fiberImg = 1;
                nImgFiber++;
                for (i = 0; i < nAll; i++) {
                    roiManager("select", i);
                    getStatistics(sa, smean, smin, smax);
                    if (smax > 0) onFiber[i] = 1;
                }
                run("Select None");
            } else {
                print("Maschera del bastoncino di dimensioni diverse dall'immagine " + name + ": non applicata");
            }
            selectImage("fmask"); close();
        } else {
            print("Maschera del bastoncino non trovata: immagine " + name + " senza controllo del bastoncino");
        }
    }
    selectImage("cellmap");

    // ---- 5a) etichette di Chula ----
    nPts = newArray(nAll);
    cls  = newArray(nAll); Array.fill(cls, -1);       // -1 = nessuna etichetta
    cellSnap = newArray(nAll);                         // 1 = etichetta assegnata con la tolleranza
    labX = newArray(0); labY = newArray(0); labC = newArray(0); labV = newArray(0); labS = newArray(0);
        if (hasLabels) {
        labPath = labDir + base + ".txt";
        if (File.exists(labPath)) {
            lines = split(File.openAsString(labPath), "\n");
            for (j = 0; j < lines.length; j++) {
                tok = split(lines[j]);
                if (tok.length < 3) continue;
                lx = parseInt(tok[0]); ly = parseInt(tok[1]); lc = parseInt(tok[2]);
                if (isNaN(lx) || isNaN(ly) || isNaN(lc)) continue;
                v = 0;
                if (lx >= 0 && ly >= 0 && lx < w && ly < h) v = getPixel(lx, ly);
                snapped = 0;
                if (v == 0 && SNAP_R > 0) {
                    best = SNAP_R * SNAP_R + 1;
                    for (dy = -SNAP_R; dy <= SNAP_R; dy++) {
                        for (dx = -SNAP_R; dx <= SNAP_R; dx++) {
                            d2 = dx * dx + dy * dy;
                            if (d2 > SNAP_R * SNAP_R || d2 >= best) continue;
                            px = lx + dx; py = ly + dy;
                            if (px < 0 || py < 0 || px >= w || py >= h) continue;
                            pv = getPixel(px, py);
                            if (pv > 0) { best = d2; v = pv; }
                        }
                    }
                    if (v > 0) snapped = 1;
                }
                labX = Array.concat(labX, lx); labY = Array.concat(labY, ly);
                labC = Array.concat(labC, lc); labV = Array.concat(labV, v);
                labS = Array.concat(labS, snapped);
                if (v > 0) {
                    c = v - 1;
                    nPts[c] = nPts[c] + 1;
                    if (nPts[c] == 1) cls[c] = lc; else cls[c] = -2;
                    if (snapped == 1) cellSnap[c] = 1;
                }
            }
        } else {
            print("Etichette non trovate per " + name);
        }
    }
    selectImage("cellmap"); close();


    // ---- 5b) motivo di scarto di ogni cellula ----
    //   flags[i*7 + k] = 1 se la cellula i ha il problema k (k = 1..6, come MOT)
    flags = newArray(nAll * 7);
    cellMot = newArray(nAll);                                // primo motivo, 0 = buona
    nGood = 0; nDisc = 0; nEdgeC = 0; nFibC = 0;
    for (i = 0; i < nAll; i++) {
        if (hasLabels && cls[i] == -1) flags[i * 7 + 1] = 1;
        if (cls[i] == 10) flags[i * 7 + 2] = 1;
        if (cls[i] == -2) flags[i * 7 + 3] = 1;
        if (isEdge[i] == 1)   flags[i * 7 + 4] = 1;
        if (onFiber[i] == 1)  flags[i * 7 + 5] = 1;
        if (cellSnap[i] == 1) flags[i * 7 + 6] = 1;
        m = 0;
        for (k = 6; k >= 1; k--) if (flags[i * 7 + k] == 1) m = k;   // il primo nell'ordine
        cellMot[i] = m;
        segFirst[m] = segFirst[m] + 1;
        for (k = 1; k <= 6; k++) segFlag[k] = segFlag[k] + flags[i * 7 + k];
        if (m == 0) nGood++; else nDisc++;
        nEdgeC += isEdge[i];
        nFibC  += onFiber[i];
    }

    // ---- 5c) esito di ogni etichetta ----
    nFound = 0; nMerged = 0; nEdgeL = 0; nNot = 0;
    labText = "";
    for (j = 0; j < labX.length; j++) {
        v = labV[j];
        if (v == 0)                 { out = "not_found"; nNot++; }
        else if (isEdge[v - 1] == 1){ out = "edge";      nEdgeL++; }
        else if (nPts[v - 1] > 1)   { out = "merged";    nMerged++; }
        else                        { out = "found";     nFound++; }
        if (v == 0) { lm = "non_trovata"; jj = 1; cellId = ""; }
        else {
            m = cellMot[v - 1];
            cellId = "" + v;
            if (m == 0) { lm = "buona"; jj = 0; } else { lm = MOT[m]; jj = m; }
        }
        lc = labC[j];
        if (lc >= 0 && lc <= 12) {
            labCnt[lc * 8 + jj] = labCnt[lc * 8 + jj] + 1;
            labCnt[lc * 8 + 7]  = labCnt[lc * 8 + 7] + 1;
        }
        labText = labText + base + "," + labX[j] + "," + labY[j] + "," + lc + "," + out + "," + lm + "," + cellId + "," + labS[j] + "\n";
    }
    if (lengthOf(labText) > 0)
        File.append(substring(labText, 0, lengthOf(labText) - 1), outDir + "labels.csv");

    // ---- 5d) descrittori, per TUTTE le cellule (anche sul bordo) ----
    selectImage("intens");
    allText = ""; goodText = ""; discText = "";
    for (i = 0; i < nAll; i++) {
        roiManager("select", i);
        area  = getValue("Area");
        per   = getValue("Perim.");
        feret = getValue("Feret");
        minF  = getValue("MinFeret");
        circ  = getValue("Circ.");
        sol   = getValue("Solidity");
        mean  = getValue("Mean");
        sd    = getValue("StdDev");
        skew  = getValue("Skew");
        cx    = getValue("X");
        cy    = getValue("Y");

        // texture dall'istogramma dei livelli di grigio dentro la cellula (corso, Lezione 15)
        getHistogram(hv, hc, 256);
        tot = 0; for (k = 0; k < 256; k++) tot += hc[k];
        mm = 0;  for (k = 0; k < 256; k++) mm += k * hc[k] / tot;
        varz = 0; unif = 0; ent = 0;
        for (k = 0; k < 256; k++) {
            p = hc[k] / tot;
            varz += (k - mm) * (k - mm) * p;
            unif += p * p;
            if (p > 0) ent -= p * log(p) / log(2);
        }
        rough = 1 - 1 / (1 + varz / (255 * 255));   // varianza normalizzata a [0,1]

        // convexity: perimetro dell'involucro convesso / perimetro
        run("Convex Hull");
        cper = getValue("Perim.");

        // CenterRatio: intensita' media della regione centrale / intensita' media della cellula
        roiManager("select", i);
        run("Scale... ", "x=" + CENTER_SCALE + " y=" + CENTER_SCALE + " centered");
        cmean = getValue("Mean");

        // descrittori di Fourier del contorno ricampionato a passo ~1 px
        roiManager("select", i);
        run("Interpolate", "interval=1 adjust");
        getSelectionCoordinates(xs, ys);
        fd = fourierDescriptors(xs, ys, N_HARM);

        eqd = sqrt(4 * area / PI);
        row = base + "," + (i + 1) + "," + cls[i] + "," + MOT[cellMot[i]];
        for (k = 1; k <= 6; k++) row = row + "," + flags[i * 7 + k];
        row = row + "," + d2s(cx, 2) + "," + d2s(cy, 2) + "," +
              area + "," + d2s(per, 3) + "," + d2s(eqd, 3) + "," + d2s(feret, 3) + "," + d2s(minF, 3) + "," +
              d2s(circ, 4) + "," +                              // Formfactor = 4*pi*A/P^2
              d2s(4 * area / (PI * feret * feret), 4) + "," +   // Roundness = 4A/(pi*Dmax^2)
              d2s(feret / minF, 4) + "," +                      // Aspect ratio = Dmax/Dmin
              d2s(cper / per, 4) + "," +                        // Convexity = Pconv/P
              d2s(sol, 4) + "," +                               // Solidity = A/Aconv
              d2s(eqd / feret, 4) + "," +                       // Compactness = sqrt(4A/pi)/Dmax
              d2s(mean, 3) + "," + d2s(sd, 3) + "," + d2s(skew, 4) + "," +
              d2s(rough, 5) + "," + d2s(unif, 5) + "," + d2s(ent, 4) + "," +
              d2s(cmean / mean, 4);
        for (q = 0; q < fd.length; q++) row = row + "," + d2s(fd[q], 5);
        allText = allText + row + "\n";
        if (cellMot[i] == 0) goodText = goodText + row + "\n";
        else             discText = discText + row + "\n";
    }
    run("Select None");
    appendRows(allText,  outDir + "cells_all.csv");
    if (hasLabels) {
        appendRows(goodText, outDir + "cells_good.csv");
        appendRows(discText, outDir + "cells_discarded.csv");
}


    // ---- immagine di controllo ----
    if (SAVE_QC) {
        open(dir + name);
        qcImg = getTitle();
        run("Set Scale...", "distance=0 known=0 unit=pixel");
        if (nAll > 0) {
            roiManager("deselect");
            roiManager("Set Line Width", 1);
            for (i = 0; i < nAll; i++) {
                roiManager("select", i);
                roiManager("Set Color", QC_COL[cellMot[i]]);
            }
            roiManager("deselect");
            run("Select None");
            run("From ROI Manager");
        }
        if (fiberImg == 1) {                       // contorno della maschera del bastoncino
            open(fiberPath);
            rename("fmask");
            setThreshold(128, 255);
            run("Create Selection");
            Roi.copy();
            selectImage(qcImg);
            Roi.paste();
            Overlay.addSelection("cyan", 1);
            run("Select None");
            selectImage("fmask"); close();
            selectImage(qcImg);
        }
        for (j = 0; j < labX.length; j++) {
            if (labV[j] == 0) {
                makeOval(labX[j] - 8, labY[j] - 8, 16, 16);
                Overlay.addSelection("red", 2);
            } else if (labS[j] == 1) {
                makeOval(labX[j] - 6, labY[j] - 6, 12, 12);
                Overlay.addSelection("orange", 2);
            }
        }
        run("Select None");
        if (Overlay.size > 0) run("Flatten");
        saveAs("Jpeg", outDir + "qc" + File.separator + base + "_qc.jpg");
    }

    run("Close All");
    return base + "," + peak + "," + upper + "," + d2s(amed, 0) + "," + nAll + "," + nGood + "," + nDisc + "," +
           nEdgeC + "," + nFibC + "," + fiberImg + "," +
           labX.length + "," + nFound + "," + nMerged + "," + nEdgeL + "," + nNot;
}

function appendRows(txt, path) {
    if (lengthOf(txt) > 0) File.append(substring(txt, 0, lengthOf(txt) - 1), path);
}

// ---------------------------------------------------------------------
//  Riepilogo degli scarti (riepilogo_scarti.txt)
// ---------------------------------------------------------------------
function makeReport(nImg, inDir) {
    getDateAndTime(yy, mo, dw, dd, hh, mi, ss, ms);
    nl = "\n";
    r = "RIEPILOGO DEGLI SCARTI - macro di training v2" + nl;
    r = r + "Data: " + dd + "/" + (mo + 1) + "/" + yy + "   Immagini: " + nImg +
            "   (con il controllo del bastoncino: " + nImgFiber + ")" + nl;
    r = r + "Cartella immagini: " + inDir + nl + nl;

    // ---- 1) cellule segmentate ----
    tot = 0; for (k = 0; k <= 6; k++) tot += segFirst[k];
    nNoLab = segFirst[1];
    nLab = tot - nNoLab;
    nDiscLab = nLab - segFirst[0];
    r = r + "1) CELLULE SEGMENTATE DALLA MACRO" + nl + nl;
    r = r + padR("Oggetti segmentati", 34) + padL(tot, 8) + nl;
    r = r + padR("  senza etichetta (scartati)", 34) + padL(nNoLab, 8) + padL(pct(nNoLab, tot), 9) + "  degli oggetti" + nl;
    r = r + padR("  con etichetta", 34) + padL(nLab, 8) + padL(pct(nLab, tot), 9) + "  degli oggetti" + nl + nl;
    r = r + "Delle " + nLab + " cellule con etichetta:" + nl;
    r = r + padR("  buone (cells_good.csv)", 34) + padL(segFirst[0], 8) + padL(pct(segFirst[0], nLab), 9) + nl;
    r = r + padR("  scartate", 34) + padL(nDiscLab, 8) + padL(pct(nDiscLab, nLab), 9) + nl;
    for (k = 2; k <= 6; k++)
        r = r + padR("    " + MOT[k], 34) + padL(segFirst[k], 8) + padL(pct(segFirst[k], nLab), 9) + nl;
    r = r + nl + "Ogni cellula e' contata una volta sola, sotto il primo motivo nell'ordine:" + nl;
    r = r + "senza_etichetta, classe_10, unite, bordo, bastoncino, snapped." + nl + nl;
    r = r + "Cellule segmentate che hanno ciascun problema, anche insieme ad altri:" + nl;
    for (k = 1; k <= 6; k++)
        r = r + padR("  " + MOT[k], 34) + padL(segFlag[k], 8) + padL(pct(segFlag[k], tot), 9) + "  degli oggetti" + nl;
    r = r + nl;

    // ---- 2) etichette di Chula per gruppo ----
    cols = newArray("buona", "non_trov", "classe_10", "unite", "bordo", "bastonc", "snapped", "totale");
    order = newArray(7, 0, 1, 3, 4, 5, 6, 2);      // totale, buona, non trovata, unite, bordo, bastoncino, snapped, classe 10
    r = r + "2) ETICHETTE DI CHULA PER GRUPPO (numero di etichette)" + nl + nl;
    r = r + reportTable(cols, order, false);
    r = r + nl + "   Le stesse righe in percentuale delle etichette del gruppo" + nl + nl;
    r = r + reportTable(cols, order, true);
    r = r + nl;

    // ---- 3) note ----
    r = r + "NOTE" + nl;
    r = r + "- buona: l'etichetta e' l'unica in una cellula che non ha nessun motivo di scarto;" + nl;
    r = r + "  le etichette buone sono tante quante le righe di cells_good.csv." + nl;
    r = r + "- non_trov: il punto di Chula non cade in nessuna cellula, nemmeno con la tolleranza di " + SNAP_R + " px." + nl;
    r = r + "- Le altre colonne danno il motivo di scarto della cellula in cui cade l'etichetta," + nl;
    r = r + "  con lo stesso ordine di priorita' della sezione 1." + nl;
    r = r + "- unite: nella sezione 1 si contano le cellule (una cellula unita contiene 2 o piu' etichette)," + nl;
    r = r + "  nella sezione 2 le etichette." + nl;
    r = r + "- Due cellule unite in un solo contorno con una sola etichetta non si possono riconoscere" + nl;
    r = r + "  dalle etichette: finiscono tra le buone o tra le senza etichetta e non sono contate qui." + nl;
    return r;
}

function reportTable(cols, order, asPct) {
    nl = "\n";
    t = padR("Gruppo", 22);
    for (q = 0; q < order.length; q++) t = t + padL(cols[order[q]], 10);
    t = t + nl;
    sums = newArray(8);
    for (c = 0; c <= 12; c++) {
        t = t + padR("" + c + " " + CLASS_NAMES[c], 22);
        for (q = 0; q < order.length; q++) {
            jj = order[q];
            val = labCnt[c * 8 + jj];
            sums[jj] = sums[jj] + val;
            if (asPct && jj != 7) t = t + padL(pct(val, labCnt[c * 8 + 7]), 10);
            else                  t = t + padL(val, 10);
        }
        t = t + nl;
    }
    t = t + padR("Totale", 22);
    for (q = 0; q < order.length; q++) {
        jj = order[q];
        if (asPct && jj != 7) t = t + padL(pct(sums[jj], sums[7]), 10);
        else                  t = t + padL(sums[jj], 10);
    }
    return t + nl;
}

function pct(a, b) {
    if (b == 0) return "-";
    return d2s(100 * a / b, 1) + "%";
}
function padL(s, n) { s = "" + s; while (lengthOf(s) < n) s = " " + s; return s; }
function padR(s, n) { s = "" + s; while (lengthOf(s) < n) s = s + " "; return s; }

// ---------------------------------------------------------------------
//  Descrittori di Fourier del contorno s(k) = x(k) + i y(k), k = 0..K-1
//  a(u) = sum_k s(k) exp(-j 2 pi u k / K), u = -M..M, u != 0
//  - a(0) escluso        -> invarianza alla traslazione
//  - moduli |a(u)|       -> invarianza a rotazione e punto di partenza
//  - diviso per |a(1)|   -> invarianza alla scala
//  - se |a(-1)| > |a(1)| il contorno e' percorso al contrario: si scambiano u e -u
//  Restituisce [FDdev, |a(2)|..|a(M)|, |a(-1)|..|a(-M)|], normalizzati.
//  FDdev = radice della somma dei quadrati di tutti i |a(u)|/|a(1)| con u != 0, 1
//          (0 per un cerchio perfetto).
// ---------------------------------------------------------------------
function fourierDescriptors(xs, ys, M) {
    K = xs.length;
    mag = newArray(2 * M + 1);
    for (u = -M; u <= M; u++) {
        if (u == 0) continue;
        sr = 0; si = 0;
        for (k = 0; k < K; k++) {
            ang = -2 * PI * u * k / K;
            cs = cos(ang); sn = sin(ang);
            sr += xs[k] * cs - ys[k] * sn;
            si += xs[k] * sn + ys[k] * cs;
        }
        mag[u + M] = sqrt(sr * sr + si * si);
    }
    if (mag[M - 1] > mag[M + 1]) {
        for (u = 1; u <= M; u++) { tmp = mag[M + u]; mag[M + u] = mag[M - u]; mag[M - u] = tmp; }
    }
    a1 = mag[M + 1];
    out = newArray(1 + (M - 1) + M);
    dev = 0;
    p = 1;
    for (u = 2; u <= M; u++) { v = mag[M + u] / a1; out[p] = v; p++; dev += v * v; }
    for (u = 1; u <= M; u++) { v = mag[M - u] / a1; out[p] = v; p++; dev += v * v; }
    out[0] = sqrt(dev);
    return out;
}
