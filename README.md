# RedBloodCells-categorizer

An interpretable, end-to-end morphological analysis pipeline for automated segmentation, feature extraction, and classification of red blood cells (RBCs) from peripheral blood smear microscopy images, trained and validated on the **Chula-RBC-12** dataset.

---

## Origin & Academic Context

This repository is a personal reworking of a graduate group project originally developed for the **Image Processing** course (Academic Year **2026–2027**) at the **University of Bologna (Alma Mater Studiorum – Università di Bologna)**, taught by **Prof. Nico Lanconelli**.

The foundational segmentation methodology, descriptor selection, and logistic classification framework were designed collaboratively by the course project team:

> **Rebecca, Anna, Caterina, Tommaso, Sofia, Lisa, Lorenzo, Ivan, Mila and me.**

The original university group repository is preserved at [Tommygriso/Imaging_RedBloodCells](https://github.com/Tommygriso/Imaging_RedBloodCells.git). Building upon that, this repository restructures the workflow into an architecture capable of both benchmarking and autonomous clinical inference, while introducing a post-testing evaluation suite.

---

## Standalone Tool Release

If you are looking to **use the classifier directly on new microscopy images** without cloning the full development, training, and benchmarking environment, download the latest packaged version from the **Releases** section.

Each release archive bundles only the four operational files required for real-world inference, together with a step-by-step `README` user guide:

- `make_fiber_mask.py` — Optional optical calibration utility that estimates and masks fixed optical artifacts (e.g., dust or fibers on the microscope lens) via pixel-wise median stacking.
- `RBC_finder.ijm` — ImageJ/Fiji macro for flat-field illumination correction, adaptive segmentation, clump splitting, and extraction of 30 descriptors.
- `RBC_categorizer.py` — Standalone Python inference script that applies the trained classifier to the extracted descriptors and outputs per-cell predictions and sample-level morphological counts.
- `modello_logistico.json` — Parameters of the trained multinomial logistic regression model (feature means, standard deviations, class weights, intercepts, and Softmax confidence threshold).

---

## Overview of the Tool & Methodology

This tool pairs classical processing in **Fiji/ImageJ** with a **multinomial logistic regression** classifier in **Python**. The idea is to avoid using AI "black-box" training: every classification decision can be traced back to measurable physical properties of the cell and a deterministi training method.

### 1. Segmentation & Feature Extraction (`Macros/RBC_finder.ijm`)
A single macro serves all three stages of the lifecycle (**Training**, **Testing**, and **Production**). When pointed to an input folder, the macro automatically inspects its contents: if both `Dataset/` and `Label/` subdirectories are found (or if a label directory is supplied), it runs in supervised validation mode (for testing); otherwise, it switches seamlessly to production mode (for real diagnosis).

For each RGB image, the macro performs:
1. **Green-channel extraction and flat-field illumination correction** using a rolling-ball background estimate ($r = 50\text{ px}$), normalizing background intensity to $\sim 200$.
2. **Otsu thresholding and hole filling** to recover the central pallor of erythrocytes without morphological opening (which would erode thin morphological signatures such as teardrop tails).
3. **Selective watershed separation**, triggered exclusively on cell clumps whose area exceeds $1.5\times$ the per-image median cell area, preserving isolated abnormal morphologies.
4. **Geometric filtering and optical artifact masking**, rejecting debris or unsplit clusters outside $[0.15,\, 3.0]\times$ the median area, flagging boundary-truncated cells, and optionally intersecting detections with `fiber_mask.png`.
5. **Extraction of 30 quantitative descriptors** per cell, covering size (`Area`, `Perimeter`, `EquivDiam`, `Feret`, `MinFeret`), shape (`Formfactor`, `Roundness`, `AspectRatio`, `Convexity`, `Solidity`, `Compactness`), grayscale intensity and texture (`Mean`, `StdDev`, `Skew`, `Roughness`, `Uniformity`, `Entropy`, `CenterRatio`), and scale/rotation-invariant **Fourier contour descriptors** (`FDdev`, `FDp2..8`, `FDm1..8`).

### 2. Classification Engine (`analysis/train/` & `analysis/test/RBC_categorizer.py`)
The classifier models the 12 valid morphological classes of Chula-RBC-12 (excluding class `10: Uncategorised`, which has no coherent morphological archetype). Features are standardized against training-set statistics and combined via a linear scoring function passed through a Softmax layer.

During training (`analysis/train/regressione_logistica.py`), weights are learned by minimizing $L_2$-regularized cross-entropy with **equal class weighting ($1/12$ per class)**. Equal weighting prevents the dominant `Normal` population from overwhelming rare pathological morphologies. At inference time (`analysis/test/RBC_categorizer.py`), cells whose maximum Softmax probability falls below the calibrated confidence threshold (`soglia_ignota`) are conservatively assigned to an **Unknown (`-1`)** category rather than forced into an unreliable diagnosis.

Like the ImageJ macro, `RBC_categorizer.py` is dual-mode: it always exports the autonomous per-cell predictions (`predizioni_cellule.csv`) and sample composition (`riepilogo_campione.csv`), and automatically executes full ground-truth benchmarking whenever `labels.csv` is present.

---

## Repository Structure

All intermediate feature tables and final validation artifacts are versioned in the repository so that the analysis and figures can be inspected or regenerated without downloading the raw 180 MB Chula-RBC-12 imagery. Heavy image directories (`Original Dataset/`, `split/*/Dataset/`, and `results/*/qc/`) are excluded via `.gitignore`.

```text
RedBloodCells-categorizer/
├── README.md                              # Project overview, methodology, and validation summary
├── requirements.txt                       # Python dependencies (numpy, pandas, matplotlib, scipy, pillow)
├── split_dataset.py                       # Stratified block-wise train/test splitter (75% / 25%)
├── VERSIONI.md                            # Development changelog across project iterations
├── documentation/                         # Detailed methodology notes, exclusion criteria, and descriptor specs
├── Macros/
│   ├── RBC_finder.ijm                     # Unified ImageJ/Fiji macro (Training / Testing / Production)
│   ├── make_fiber_mask.py                 # Median-stack generator for fixed optical artifact masks
│   ├── fiber_mask.png                     # Pre-computed optical fiber mask for Chula images 1–49
│   └── README.md                          # Technical walkthrough of the segmentation pipeline
├── analysis/
│   ├── train/
│   │   ├── regressione_logistica.py       # Multinomial logistic regression training script (NumPy/Adam)
│   │   ├── METODO.md                      # Mathematical formulation of the linear classifier
│   │   └── results/
│   │       └── modello_logistico.json     # Trained weights, standardization stats, and confidence threshold
│   └── test/
│       ├── RBC_categorizer.py             # Dual-mode inference & ground-truth validation script
│       ├── RBC_test.py                    # Post-testing statistical suite & 10 ROOT-inspired diagnostic plots
│       └── results/
│           ├── risultati_per_etichetta.csv # Label-by-label validation outcomes on SD#2
│           ├── predizioni_cellule.csv     # Autonomous per-cell predictions
│           ├── riepilogo_campione.csv     # Sample-level morphological distribution
│           └── grafici/                   # All 10 validation figures + riepilogo_metriche_test.csv
└── results/
    ├── train/                             # Extracted descriptors & discard reports for SD#1 (449 images)
    └── test/                              # Extracted descriptors & labels for SD#2 (172 images)
```

---

## Validation Protocol & Testing Results (SD#2)

### Dataset Partitioning
To ensure enough training material and not-trained-on testing material, `split_dataset.py` divide the 621 annotated images of Chula-RBC-12 between the training set (**SD#1**, 449 images, ~75%) or the held-out test set (**SD#2**, 172 images, ~25%), balancing all 12 morphological classes simultaneously (each class lies between 73% and 76% in training).

### Testing Performance
Post-testing analysis is performed by `analysis/test/RBC_test.py`, which computes per-class **Purity**, **Algorithm Efficiency**, **Method Efficiency** and **Yield Ratio**, together with $1\sigma$ Wilson binomial uncertainties.

Out of **5,566** annotated points in SD#2, **319** are excluded by geometric/domain rules (edge-truncated cells, optical fiber overlap, or class `10: Uncategorised`), leaving **5,247** valid ground-truth RBCs:

- **Segmentation recovery:** **5,200 / 5,247 (99.1%)** valid cells are cleanly isolated and passed to the classifier. Segmentation losses are minimal (**0.4%** not found; **0.5%** merged), confirming that the bottleneck lies in linear class separability rather than cell detection.
- **Accuracy on classified cells** (excluding the **16.0%** rejected as `Unknown`): **68.88%** (`3,002 / 4,358`).
- **Accuracy on evaluated cells** (including `Unknown`): **57.73%** (`3,002 / 5,200`).
- **End-to-end pipeline efficiency on SD#2:** **57.21%** (`3,002 / 5,247`).
- **Macro-averaged metrics across all 12 classes:** Purity **65.21%**, Algorithm Efficiency **65.22%**, Method Efficiency **64.69%**.

| Class | Purity [%] | Alg. Efficiency [%] | Method Efficiency [%] | Yield Ratio (Met.) | Primary Confusion ($N$) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **0 – Normal** | 87.2 ± 1.2 | 45.1 ± 1.3 | 44.8 ± 1.3 | 0.51 | Stomatocyte (148) |
| **1 – Macrocyte** | 58.0 ± 3.0 | 91.0 ± 2.2 | 91.0 ± 2.2 | 1.57 | Stomatocyte (5) |
| **2 – Microcyte** | 35.1 ± 3.2 | 69.6 ± 4.3 | 69.6 ± 4.3 | 1.98 | Normal (5) |
| **3 – Spherocyte** | 89.9 ± 1.2 | 68.1 ± 1.6 | 67.7 ± 1.6 | 0.75 | Normal (46) |
| **4 – Target cell** | 73.5 ± 2.4 | 39.9 ± 1.9 | 39.0 ± 1.9 | 0.53 | Stomatocyte (173) |
| **5 – Stomatocyte** | 43.8 ± 2.0 | 60.1 ± 2.3 | 60.1 ± 2.3 | 1.37 | Hypochromia (36) |
| **6 – Ovalocyte** | 70.2 ± 2.1 | 69.1 ± 2.1 | 68.9 ± 2.1 | 0.98 | Elliptocyte (58) |
| **7 – Teardrop** | 61.7 ± 5.0 | 77.3 ± 4.8 | 77.3 ± 4.8 | 1.25 | Schistocyte (4) |
| **8 – Burr cell** | 62.4 ± 3.4 | 67.7 ± 3.4 | 67.7 ± 3.4 | 1.08 | Spherocyte (8) |
| **9 – Schistocyte** | 68.2 ± 3.1 | 70.7 ± 3.1 | 67.9 ± 3.1 | 1.00 | Microcyte (15) |
| **11 – Hypochromia** | 58.8 ± 3.0 | 61.7 ± 3.1 | 60.0 ± 3.1 | 1.02 | Stomatocyte (15) |
| **12 – Elliptocyte** | 73.6 ± 2.8 | 62.2 ± 2.9 | 62.2 ± 2.9 | 0.84 | Ovalocyte (85) |

---

### Diagnostic Visualizations & Discussion

The suite in `analysis/test/RBC_test.py` produces 10 figures stored under `analysis/test/results/grafici/`. The key diagnostic findings are summarized below.

#### Migration Matrices & Unlabelled Control Rows
<!-- Insert: analysis/test/results/grafici/1_matrice_migrazione_conteggi.png -->
![Absolute Migration Matrix on SD#2](analysis/test/results/grafici/1_matrice_migrazione_conteggi.png)
*Figure 1 — Absolute count migration matrix on SD#2 (logarithmic color scale). The main 12 × 15 block maps ground-truth hematologist labels against predicted classes and non-classified outcomes (`Ignota`, `Non trov.`, `Unita`). The detached upper diagnostic block tracks two non-verifiable control populations excluded from performance metrics: explicitly uncategorizable labels (`10:Inclassificabile`) and valid segmented cells lacking hematologist annotations (`Senza Label`), highlighting how the tool behaves under real-world blind conditions.*

<!-- Insert: analysis/test/results/grafici/2_matrice_migrazione_percentuale.png -->
![Row-Normalized Migration Matrix on SD#2](analysis/test/results/grafici/2_matrice_migrazione_percentuale.png)
*Figure 2 — Row-normalized migration matrix [%]. Diagonal entries correspond directly to per-class Method Efficiency, allowing direct comparison between abundant classes (e.g., Normal) and rare morphologies (e.g., Teardrop, Microcyte).*

#### Performance Breakdown, Yield Bias & Morphological Interpretability
<!-- Insert: analysis/test/results/grafici/3_performance_purezza_efficienze.png -->
![Purity and Efficiencies per Class](analysis/test/results/grafici/3_performance_purezza_efficienze.png)
*Figure 3 — Per-class Purity, Algorithm Efficiency, and Method Efficiency with $1\sigma$ Wilson binomial error bars. The near-identity between the center and right panels demonstrates that segmentation losses from `RBC_finder.ijm` are negligible across all 12 classes.*

<!-- Insert: analysis/test/results/grafici/5_yield_ratio_classi.png -->
![Class Yield Ratio on SD#2](analysis/test/results/grafici/5_yield_ratio_classi.png)
*Figure 4 — Yield Ratio ($N_{\text{pred}} / N_{\text{true}}$) per class. Equal class weighting ($1/12$) during training tightens the decision boundary of `Normal` cells (Yield = 0.51, Purity = 87.2%), routing borderline normocytes into `Unknown` or `Stomatocyte` while over-estimating rare classes such as `Microcyte` (1.98) and `Macrocyte` (1.57).*

<!-- Insert: analysis/test/results/grafici/6_motivi_errore_classi.png -->
![Error Cause Decomposition](analysis/test/results/grafici/6_motivi_errore_classi.png)
*Figure 5 — Stacked decomposition of missed detections ($100\% - \text{Method Efficiency}$). For `Normal` cells, the dominant loss is conservative rejection into `Unknown` (gray) rather than misclassification; conversely, for `Target` and `Elliptocyte` cells, errors stem from structured morphological overlap with `Stomatocyte` and `Ovalocyte`, respectively.*

<!-- Insert: analysis/test/results/grafici/10_descrittori_confusioni.png -->
![Descriptor Contributions to Top-1 Confusions](analysis/test/results/grafici/10_descrittori_confusioni.png)
*Figure 6 — Linear interpretability of the top-1 confusion for each class: top-5 descriptor families (Spearman $|\rho| \ge 0.9$ grouped) driving misclassified test cells away from their training-set prototype toward the competing class.*

**Key Takeaways:**
- **Strong morphological discriminators:** Classes with distinctive size or contour signatures achieve strong standalone performance, including `Macrocyte` (91.0% efficiency), `Spherocyte` (89.9% purity), `Teardrop` (77.3% efficiency), and `Schistocyte` (70.7% algorithm efficiency).
- **Physically coherent confusions:** The dominant misclassifications occur between morphologically continuous or topologically similar phenotypes—most notably `Elliptocyte` $\leftrightarrow$ `Ovalocyte` (continuous elongation along `AspectRatio`) and `Target`/`Normal` $\rightarrow$ `Stomatocyte` (variations in central pallor `CenterRatio` and internal texture that are challenging to separate with a strictly linear hyperplane).
- **Dataset selection bias & blind-mode robustness:** In the detached upper control rows of Figure 1, **23.8%** (`10/42`) of `10:Inclassificabile` cells and roughly **25%** (`1,961` cells) of unlabelled segmented objects are intercepted by the `Unknown` threshold—substantially above the 16.0% rejection rate observed on cleanly annotated cells. This confirms that the confidence filter actively shields downstream clinical counts from ambiguous or atypical objects not curated by the dataset annotators.

---

## References & Acknowledgments

### Dataset & Literature
- **Chula-RBC-12 Dataset:** Oxidation in Red Cell Disorders Research Unit & The Perceptual Intelligent Computing Lab (PIC Lab), Chulalongkorn University (2021). *Chula-RBC-12-Dataset* (Version v1.1, MIT License). Available at [GitHub](https://github.com/Chula-PIC-Lab/Chula-RBC-12-Dataset) and Zenodo: [doi:10.5281/zenodo.5656057](https://doi.org/10.5281/zenodo.5656057).
- **Reference Paper:** Naruenatthanaset, K., Chalidabhongse, T. H., Palasuwan, D., Anantrasirichai, N., & Palasuwan, A. (2021). *Red Blood Cell Segmentation with Overlapping Cell Separation and Classification on Imbalanced Dataset*. arXiv preprint [arXiv:2012.01321](https://arxiv.org/abs/2012.01321).

### Software & Image Processing Platforms
In accordance with the official ImageJ/Fiji citation guidelines, this project acknowledges the following platforms:
- **Fiji:** Schindelin, J., Arganda-Carreras, I., Frise, E., Kaynig, V., Longair, M., Pietzsch, T., Preibisch, S., Rueden, C., Saalfeld, S., Schmid, B., Tinevez, J.-Y., White, D. J., Hartenstein, V., Eliceiri, K., Tomancak, P., & Cardona, A. (2012). *Fiji: an open-source platform for biological-image analysis*. Nature Methods, 9(7), 676–682. [doi:10.1038/nmeth.2019](https://doi.org/10.1038/nmeth.2019).

### Original Project Repository
- University of Bologna (UniBo) Image Processing 2026–2027 group repository: [https://github.com/Tommygriso/Imaging_RedBloodCells.git](https://github.com/Tommygriso/Imaging_RedBloodCells.git).

### AI-Assisted Development Disclosure
During the development and refactoring of this project, **Claude (Anthropic)** and **Gemini (Google)** were used as technical coding assistants to help translate our methodological ideas into clean, maintainable ImageJ macro and Python implementations and structure repository documentation. All segmentation strategies, experimental validations and analytical interpretations remain the responsibility of the authors.
