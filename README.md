# Central-Bank Communication as a Fragility Network

**Replication package for:**

> Vallarino, D. (2026). *Central-Bank Communication as a Fragility Network: Curvature, Spectral Amplification, and Tone-Avalanche Persistence.* Working paper.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Made with LaTeX](https://img.shields.io/badge/Made%20with-LaTeX-1f425f.svg)](https://www.latex-project.org/)

---

## Overview

This repository contains the complete replication package for a paper that studies central-bank communication as a **global, dynamic network of tone transmission** rather than as a sequence of isolated country-level events. The empirical analysis is built on the Monetary Policy Statement Database (MPSD) of Baird, Benchimol, Vyshnevska, Sohn and Vyshnevskyi (2026), and covers **6,693 statements issued by 51 monetary authorities between January 1990 and December 2024**.

The paper makes three contributions:

1. **A continuous tone series and tone-avalanche events.** Each statement is scored with a financial-language sentiment model in the FinBERT family. The country-month tone series is standardized within each central bank, and *tone-avalanche events* are defined as months in which the absolute standardized tone exceeds 1.5 institution-specific standard deviations (with 2.0 and 2.5 used in robustness).
2. **A rolling network of central banks.** For each 48-month window, directed transfer-entropy edges between central banks are estimated, the strongest 10% are retained, and the resulting time-indexed network is characterized through **Forman–Ricci curvature**, the **negative-curvature share**, the **spectral radius**, algebraic connectivity, and the size of the largest connected component.
3. **Fragility-based amplification, not triggering.** Levels and short-run changes in network geometry do not robustly explain the next monthly tone event. The robust result is medium-run: in mature-network regimes, high spectral fragility and high negative-curvature regimes significantly amplify the persistence of prior tonal stress at a twelve-month horizon. The relevant interaction coefficients are **0.169 (p = 0.008)** for spectral amplification and **0.128 (p = 0.022)** for negative-curvature amplification.

The final message is that *network geometry does not explain every shock; it explains why some shocks persist*.

---

## Repository structure

```
central-bank-fragility-network/
├── README.md                      ← this file
├── LICENSE                        ← MIT
├── CITATION.cff                   ← citation metadata for GitHub
├── .gitignore
├── requirements.txt               ← Python dependencies
│
├── paper/
│   ├── central_bank_fragility.tex ← LaTeX source of the manuscript
│   ├── references.bib             ← BibTeX bibliography (105 entries)
│   └── central_bank_fragility.pdf ← compiled manuscript (40 pages)
│
├── code/
│   └── sandpile_communication_pipeline_v6.py
│                                  ← end-to-end Python pipeline
│
├── figures/                       ← figures referenced in the paper
│   ├── fig_10b_mature_interaction_coefficients_clean.png
│   ├── fig_11_spectral_amplification_12m.png
│   ├── fig_12_negative_curvature_amplification_12m.png
│   └── fig_13_estimated_tone_network_high_fragility.png
│
└── data/
    └── README.md                  ← data-access instructions (MPSD, ECI)
```

---

## Data

The paper relies on three external sources. None of them is redistributed in this repository; the `data/README.md` file documents how to obtain each one.

1. **Monetary Policy Statement Database (MPSD).** 6,693 monetary-policy statements from 51 central banks, 1990–2024. Source: Baird, Benchimol, Vyshnevska, Sohn and Vyshnevskyi (2026), *The Monetary Policy Statement Database*, in *Data Science in Central Banking*, IFC Bulletin No. 67, Chapter 14, Bank for International Settlements.
2. **Economic Complexity Index (ECI).** Used as a contextual descriptive control at the country level. Source: Harvard Growth Lab, *Atlas of Economic Complexity* (Hidalgo & Hausmann, 2009; Hausmann et al., 2014).
3. **Crisis dates.** Used only for contextual interpretation of episodes, not for outcome construction. Source: Laeven & Valencia (2020).

Sentiment scoring uses a FinBERT-family financial-language model (Araci, 2019; Huang et al., 2023). The pipeline caches sentiment-scored statements and will reuse the cache by default; full rescoring is opt-in.

---

## How to reproduce

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/central-bank-fragility-network.git
cd central-bank-fragility-network
```

### 2. Create the Python environment

```bash
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Obtain the MPSD corpus

Follow `data/README.md`. Place the corpus under a local folder and update the `DataConfig.mpsd_root` field at the top of `code/sandpile_communication_pipeline_v6.py`. Do the same for `hgl_root`, `cache_dir`, and `figures_root`.

### 4. Run the pipeline

In a Jupyter notebook or IPython session:

```python
%run code/sandpile_communication_pipeline_v6.py
```

or from a regular Python script:

```python
from code.sandpile_communication_pipeline_v6 import DataConfig, run_pipeline

cfg = DataConfig()
results = run_pipeline(cfg)
```

The pipeline performs the following steps:

1. Loads or scores the MPSD corpus with FinBERT.
2. Aggregates statement-level scores to a country-month tone series.
3. Constructs the rolling 48-month transfer-entropy network of central-bank tone interactions.
4. Computes Forman–Ricci curvature, spectral radius, negative-curvature share, algebraic connectivity, and largest-component share for every monthly snapshot.
5. Defines tone-avalanche events at thresholds 1.5, 2.0, and 2.5.
6. Estimates the three stages of the empirical model: levels, innovations, and fragility-regime interactions at 3-, 6-, and 12-month horizons.
7. Exports replication tables, model summaries, and the four figures included in the manuscript.

The pipeline is cache-aware: subsequent runs will reuse previously computed sentiment scores, networks, and panel objects. Force rebuilds are controlled by the `force_rescore_sentiment`, `force_rebuild_networks`, and `force_rebuild_panel` flags in `DataConfig`.

### 5. Compile the manuscript

From the `paper/` folder:

```bash
pdflatex central_bank_fragility
bibtex   central_bank_fragility
pdflatex central_bank_fragility
pdflatex central_bank_fragility
```

The output PDF (40 pages) is included for reference.

---

## Key empirical results

| Specification | Sample | Horizon | Interaction coef. | p-value |
|---|---|---|---|---|
| Prior tone stress × high spectral fragility | Mature | 12 months | **0.169** | **0.008** |
| Prior tone stress × high negative curvature | Mature | 12 months | **0.128** | **0.022** |
| Prior tone stress × high spectral fragility | Full   | 12 months | 0.107 | 0.087 |
| Prior tone stress × high negative curvature | Full   | 12 months | 0.075 | 0.198 |

The mature sample is defined as monthly snapshots with at least 20 active nodes and a largest-component share of at least 0.80. Three- and six-month horizons yield non-significant interactions in both samples. Standard errors are clustered at the country level; the qualitative result is preserved under Driscoll–Kraay and Newey–West alternatives. See Section 11 of the manuscript for the full robustness battery.

---

## Citation

If you use this code or paper in academic work, please cite:

```bibtex
@unpublished{vallarino2026fragility,
  author = {Vallarino, Diego},
  title  = {Central-Bank Communication as a Fragility Network:
            Curvature, Spectral Amplification, and Tone-Avalanche Persistence},
  year   = {2026},
  note   = {Working paper}
}
```

and the MPSD source:

```bibtex
@incollection{baird2026mpsd,
  author    = {Baird, C. and Benchimol, J. and Vyshnevska, V. and Sohn, W. and Vyshnevskyi, I.},
  title     = {The {Monetary} {Policy} {Statement} {Database}},
  booktitle = {Data Science in Central Banking},
  series    = {{IFC} Bulletin},
  number    = {67},
  chapter   = {14},
  publisher = {Bank for International Settlements},
  address   = {Basel},
  year      = {2026}
}
```

---

## Related work in the Sandpile Economics program

This paper is part of a broader research program that applies network geometry, self-organized criticality, and complexity-economics methods to production networks, financial systems, sovereign debt, and now monetary communication. Closely related contributions are listed in the manuscript's bibliography under the keys `vallarino2026sandpile`, `vallarino2026hall`, `vallarino2026spectral`, `vallarino2026survival`, and `vallarino2026identification`.

---

## Disclaimer

The views and interpretations in this repository and in the accompanying manuscript are those of the author and do not necessarily represent the views of the Inter-American Development Bank, IDB Invest, their Board of Directors, or the countries they represent.

---

## License

Code is released under the [MIT License](LICENSE). The manuscript text is provided for academic use and review; redistribution of the compiled PDF should preserve authorship attribution.
