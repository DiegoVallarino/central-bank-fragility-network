# Data

This folder is intentionally empty in the public repository. The empirical analysis relies on three external sources, none of which is redistributed here. This document explains how to obtain them and where to place them in your local file system before running the pipeline.

---

## 1. Monetary Policy Statement Database (MPSD)

The textual corpus consists of 6,693 monetary-policy statements issued by 51 central banks between January 1990 and December 2024. The corpus is the **MPSD** assembled by:

> Baird, C., Benchimol, J., Vyshnevska, V., Sohn, W., and Vyshnevskyi, I. (2026). The Monetary Policy Statement Database. In *Data Science in Central Banking*, IFC Bulletin No. 67, Chapter 14. Bank for International Settlements.

Follow the access instructions provided in that publication. Once obtained, place the corpus in a local folder and point the pipeline to it by setting `DataConfig.mpsd_root` at the top of `code/sandpile_communication_pipeline_v6.py`. The pipeline expects, at minimum, one record per statement containing:

- a central-bank identifier and an ISO3 country code,
- a publication date,
- the full statement text,
- a word count (computed automatically if absent).

---

## 2. Economic Complexity Index (ECI)

The Economic Complexity Index is used as a descriptive country-level control in subsidiary specifications and not as a primary regressor. The series is published by the Harvard Growth Lab through the *Atlas of Economic Complexity*:

> Hidalgo, C. A. and Hausmann, R. (2009). The building blocks of economic complexity. *Proceedings of the National Academy of Sciences*, 106(26):10570–10575.
>
> Hausmann, R., Hidalgo, C. A., Bustos, S., Coscia, M., Simoes, A., and Yildirim, M. A. (2014). *The Atlas of Economic Complexity: Mapping Paths to Prosperity*. MIT Press.

Download the country-year ECI panel from the Harvard Growth Lab data portal and save it under your local data folder. The pipeline expects a long-format CSV with columns roughly equivalent to `iso3`, `year`, and `eci`.

---

## 3. Crisis dates (contextual use only)

The crisis-event database of Laeven and Valencia (2020) is used only for the contextual interpretation of episodes in the manuscript and is *not* used in the construction of the outcome variable. The relevant reference is:

> Laeven, L. and Valencia, F. (2020). Systemic banking crises database II. *IMF Economic Review*, 68(2):307–361.

Place the CSV at the location specified by `DataConfig.crisis_path`. This file is optional; the pipeline runs without it.

---

## Local layout assumed by the pipeline

The Python script `sandpile_communication_pipeline_v6.py` is configured for a Windows path layout by default. To reproduce on Linux or macOS, edit the `DataConfig` dataclass at the top of the file and replace the four path fields:

```python
mpsd_root    = "/path/to/your/mpsd"
hgl_root     = "/path/to/your/sandpile_hgl"
cache_dir    = "/path/to/your/sandpile_hgl/cache"
figures_root = "/path/to/your/figures_output_root"
```

Once the corpus is in place, the pipeline takes care of sentiment scoring, network construction, geometric measurement, event definition, and model estimation, and writes the replication tables and figures to `figures_root/communication_curvature_v6/`.
