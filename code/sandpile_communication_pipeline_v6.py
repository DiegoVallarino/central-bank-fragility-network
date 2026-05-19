r"""
sandpile_communication_pipeline_v6.py
=====================================

Replication-ready pipeline for the paper:

    Communication Curvature and Sovereign Fragility:
    A Sandpile Model of Central Bank Tone Networks

Author      : Diego Vallarino, Ph.D.
Version     : V6
Date        : 2026-05-18

WHAT V6 DOES
------------
1. Reads already-downloaded / already-computed data whenever available.
2. Avoids re-running sentiment if the file with sentiment scores already exists.
3. Rebuilds or loads corrected W48 tone networks using a corrected transfer-entropy estimator.
4. Builds endogenous tone-avalanche events.
5. Exports replication data, tables, figures, and model summaries to:

       C:\Users\diego\OneDrive\Escritorio\figures\communication_curvature_v6

6. Keeps a copy of the main data outputs under:

       C:\Users\diego\sandpile_hgl\outputs\communication_curvature_v6

MANDATORY CITATION FOR MPSD
---------------------------
Baird, C., Benchimol, J., Vyshnevska, V., Sohn, W., & Vyshnevskyi, I. (2026).
The Monetary Policy Statement Database. In Data Science in Central Banking,
IFC Bulletin No. 67, Chapter 14. BIS.

INSTALL, IF NEEDED
------------------
pip install pandas numpy networkx scipy statsmodels matplotlib pyarrow lifelines transformers torch

USAGE IN JUPYTER
----------------
%run sandpile_communication_pipeline_v6.py

or:

from sandpile_communication_pipeline_v6 import *
cfg = DataConfig()
results = run_pipeline(cfg)
"""

from __future__ import annotations

import os
import json
import pickle
import warnings
import importlib.util
from dataclasses import dataclass, asdict
from pathlib import Path
from collections import Counter
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

from scipy.linalg import eigvals
from statsmodels.tsa.stattools import grangercausalitytests
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

SEED = 20260518
np.random.seed(SEED)


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

@dataclass
class DataConfig:
    """Centralized configuration for Diego's local Windows setup."""

    # Local source folders
    mpsd_root: str = r"C:\Users\diego\mpsd"
    hgl_root: str = r"C:\Users\diego\sandpile_hgl"
    cache_dir: str = r"C:\Users\diego\sandpile_hgl\cache"

    # User-requested export folder
    figures_root: str = r"C:\Users\diego\OneDrive\Escritorio\figures"

    # Optional local crisis file. V6 does not require it.
    crisis_path: str = r"C:\Users\diego\sandpile_hgl\laeven_valencia_2020.csv"

    # Time range
    start_year: int = 1995
    end_year: int = 2024

    # Network settings
    window_months: int = 48
    max_lag: int = 1
    edge_quantile: float = 0.90
    min_obs: int = 30
    method: str = "transfer_entropy"  # "transfer_entropy" or "granger"

    # Tone-avalanche thresholds, in country-specific standard deviations
    tone_thresholds: Tuple[float, ...] = (1.5, 2.0, 2.5)

    # Mature-network sample definition
    mature_min_nodes: int = 20
    mature_min_largest_component_share: float = 0.80

    # Sentiment settings: only used if no sentimented statements file exists
    sentiment_batch: int = 16
    use_gpu: bool = True
    force_rescore_sentiment: bool = False

    # Rebuild controls
    force_rebuild_networks: bool = False
    force_rebuild_panel: bool = False

    # External downloads are intentionally disabled by default.
    # V6 relies on local HGL files and previously computed data.
    allow_external_downloads: bool = False
    fred_api_key: Optional[str] = None

    # Output names
    run_name: str = "communication_curvature_v6"


@dataclass
class OutputPaths:
    """All output folders used by V6."""
    run_dir: Path
    data_dir: Path
    tables_dir: Path
    plots_dir: Path
    models_dir: Path
    logs_dir: Path
    legacy_work_dir: Path


def make_output_paths(cfg: DataConfig) -> OutputPaths:
    figures_root = Path(cfg.figures_root).expanduser()
    run_dir = figures_root / cfg.run_name

    paths = OutputPaths(
        run_dir=run_dir,
        data_dir=run_dir / "data",
        tables_dir=run_dir / "tables",
        plots_dir=run_dir / "plots",
        models_dir=run_dir / "models",
        logs_dir=run_dir / "logs",
        legacy_work_dir=Path(cfg.hgl_root).expanduser() / "outputs" / cfg.run_name,
    )

    for p in [
        paths.run_dir,
        paths.data_dir,
        paths.tables_dir,
        paths.plots_dir,
        paths.models_dir,
        paths.logs_dir,
        paths.legacy_work_dir,
    ]:
        p.mkdir(parents=True, exist_ok=True)

    return paths


def log(msg: str) -> None:
    print(msg, flush=True)


def save_csv_and_latex(df: pd.DataFrame, csv_path: Path, latex_path: Optional[Path] = None) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=True)
    if latex_path is not None:
        try:
            df.to_latex(latex_path, index=True, float_format="%.4f")
        except Exception as exc:
            log(f"[WARN] Could not save LaTeX table {latex_path.name}: {exc}")


# =============================================================================
# 2. MPSD LOADER
# =============================================================================

class MPSDLoader:
    """Loader for the MPSD release using Diego's local repository."""

    EXPECTED_TEXT_COLS = ("text", "statement_text", "raw_text", "body", "content")
    EXPECTED_DATE_COLS = ("date", "publication_date", "statement_date", "release_date")
    EXPECTED_CB_COLS = (
        "cb_id", "country", "country_iso3", "iso3", "central_bank", "cb", "bank"
    )

    def __init__(self, mpsd_root: str | Path):
        self.root = Path(mpsd_root).expanduser().resolve()
        if not self.root.exists():
            raise FileNotFoundError(
                f"MPSD root not found at {self.root}. Clone or check the path first."
            )
        self.processed = self.root / "data" / "processed"
        self.refs = self.root / "references"

    def _find_master_parquet(self) -> Path:
        patterns = ["*.parquet", "*.parquet.gzip", "*.pq"]
        candidates: List[Path] = []
        for pat in patterns:
            candidates.extend(self.processed.glob(pat))
        if not candidates:
            raise FileNotFoundError(f"No parquet files found in {self.processed}.")
        return max(candidates, key=lambda p: p.stat().st_size)

    @staticmethod
    def _detect_columns(df: pd.DataFrame) -> Dict[str, str]:
        cols = {c.lower(): c for c in df.columns}

        def pick(options: Tuple[str, ...]) -> str:
            for opt in options:
                if opt in cols:
                    return cols[opt]
            raise KeyError(f"None of {options} found. Got columns: {list(df.columns)}")

        return {
            "text": pick(MPSDLoader.EXPECTED_TEXT_COLS),
            "date": pick(MPSDLoader.EXPECTED_DATE_COLS),
            "cb": pick(MPSDLoader.EXPECTED_CB_COLS),
        }

    def _load_mapping_from_csv_or_json(self) -> Optional[Dict[str, str]]:
        for fname in ("countries.csv", "country_codes.csv", "cb_iso_map.csv", "countries.json"):
            f = self.refs / fname
            if not f.exists():
                continue
            try:
                m = pd.read_csv(f) if f.suffix == ".csv" else pd.read_json(f)
                cols = {c.lower(): c for c in m.columns}
                cb_col = next(
                    (cols[k] for k in ("cb_id", "cb_code", "cb", "code", "central_bank") if k in cols),
                    None,
                )
                iso_col = next(
                    (cols[k] for k in ("iso3", "iso_3", "country_iso3") if k in cols),
                    None,
                )
                if cb_col and iso_col:
                    mp = dict(zip(m[cb_col].astype(str), m[iso_col].astype(str)))
                    log(f"[MPSD] Loaded {len(mp)} CB/ISO mappings from {fname}.")
                    return mp
            except Exception as exc:
                log(f"[MPSD] Could not read mapping {fname}: {exc}")
        return None

    def _load_mapping_from_py_dictionary(self) -> Optional[Dict[str, str]]:
        dict_root = self.refs / "dictionaries"
        if not dict_root.exists():
            return None

        py_files = sorted(dict_root.glob("*.py"))
        for f in py_files:
            try:
                spec = importlib.util.spec_from_file_location(f.stem, f)
                if spec is None or spec.loader is None:
                    continue
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)

                best: Optional[Dict[str, str]] = None
                for attr in dir(mod):
                    obj = getattr(mod, attr)
                    if isinstance(obj, dict) and len(obj) > 20:
                        # Prefer dictionaries that look like ISO2->ISO3 mappings
                        keys = list(obj.keys())[:10]
                        vals = list(obj.values())[:10]
                        if all(isinstance(k, str) for k in keys) and all(isinstance(v, str) for v in vals):
                            best = {str(k): str(v) for k, v in obj.items()}
                            break

                if best is not None:
                    best["ECB"] = "EMU"
                    log(f"[MPSD] Loaded {len(best)} CB/ISO mappings from {f.name}.")
                    return best
            except Exception as exc:
                log(f"[MPSD] Could not inspect {f.name}: {exc}")
        return None

    def _build_iso_map(self) -> Dict[str, str]:
        mp = self._load_mapping_from_csv_or_json()
        if mp is None:
            mp = self._load_mapping_from_py_dictionary()
        if mp is None:
            log("[MPSD] No CB->ISO3 mapping found. Using identity map.")
            return {}
        mp["ECB"] = "EMU"
        return mp

    def load(self) -> pd.DataFrame:
        pq = self._find_master_parquet()
        log(f"[MPSD] Loading {pq.name} ({pq.stat().st_size / 1e6:.1f} MB)...")
        df = pd.read_parquet(pq)
        sch = self._detect_columns(df)

        df = df.rename(
            columns={
                sch["text"]: "statement_text",
                sch["date"]: "date",
                sch["cb"]: "cb_id",
            }
        )

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date", "statement_text"]).copy()

        iso_map = self._build_iso_map()
        if iso_map:
            df["country_iso3"] = df["cb_id"].astype(str).map(iso_map)
            n_unmapped = int(df["country_iso3"].isna().sum())
            if n_unmapped:
                unmapped_codes = sorted(df.loc[df["country_iso3"].isna(), "cb_id"].astype(str).unique())
                log(f"[MPSD] Warning: {n_unmapped} rows unmapped. Codes: {unmapped_codes}")
            df = df.dropna(subset=["country_iso3"]).copy()
        else:
            df["country_iso3"] = df["cb_id"].astype(str).str.upper()

        df = ensure_statement_columns(df)
        log(
            f"[MPSD] Loaded {len(df)} statements from "
            f"{df['country_iso3'].nunique()} central banks, "
            f"{df['date'].min().date()} to {df['date'].max().date()}."
        )
        log(f"[MPSD] ISO3 countries: {sorted(df['country_iso3'].unique())}")
        return df.reset_index(drop=True)


def ensure_statement_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize statement fields after reading from parquet or MPSD."""
    out = df.copy()

    if "date" not in out.columns:
        raise KeyError("Statements dataframe must contain a 'date' column.")
    out["date"] = pd.to_datetime(out["date"], errors="coerce")

    if "country_iso3" not in out.columns:
        raise KeyError("Statements dataframe must contain 'country_iso3'.")
    out["country_iso3"] = out["country_iso3"].astype(str).str.upper().str.strip()

    if "statement_text" not in out.columns:
        raise KeyError("Statements dataframe must contain 'statement_text'.")

    out["year_month"] = out["date"].dt.to_period("M")
    out["year"] = out["date"].dt.year

    if "word_count" not in out.columns:
        out["word_count"] = out["statement_text"].fillna("").astype(str).str.split().str.len()

    if "sentiment_llm" in out.columns:
        out["sentiment_llm"] = pd.to_numeric(out["sentiment_llm"], errors="coerce")
    if "finbert_score" in out.columns:
        out["finbert_score"] = pd.to_numeric(out["finbert_score"], errors="coerce")
    if "hawkish_score" in out.columns:
        out["hawkish_score"] = pd.to_numeric(out["hawkish_score"], errors="coerce")

    return out.dropna(subset=["date", "country_iso3", "statement_text"]).reset_index(drop=True)


# =============================================================================
# 3. SENTIMENT SCORER, ONLY USED IF NEEDED
# =============================================================================

class SentimentScorer:
    """
    Robust sentiment scorer.

    V6 expects that sentiment already exists. This class is only used if the
    sentimented statements parquet cannot be found. It first tries FinBERT and
    then tries FOMC-RoBERTa if accessible. If FOMC-RoBERTa is gated, V6 continues
    with FinBERT only.
    """

    FINBERT = "ProsusAI/finbert"
    FOMC_CANDIDATES = (
        "gtfintechlab/FOMC-RoBERTa",
        "gtfintechlab/FOMC_RoBERTa_fomc",
    )

    def __init__(self, cache_dir: str | Path, batch_size: int = 16, use_gpu: bool = True, max_chunk_tokens: int = 480):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size
        self.max_chunk_tokens = max_chunk_tokens
        self.use_gpu = use_gpu
        self._pipes: Dict[str, object] = {}

    def _device(self) -> int:
        if not self.use_gpu:
            return -1
        try:
            import torch
            return 0 if torch.cuda.is_available() else -1
        except Exception:
            return -1

    def _get_pipeline(self, model_name: str):
        if model_name in self._pipes:
            return self._pipes[model_name]

        from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline

        tok = AutoTokenizer.from_pretrained(model_name)
        mdl = AutoModelForSequenceClassification.from_pretrained(model_name)
        pipe = TextClassificationPipeline(
            model=mdl,
            tokenizer=tok,
            device=self._device(),
            top_k=None,
            truncation=True,
            max_length=512,
        )
        self._pipes[model_name] = pipe
        log(f"[Sentiment] Loaded model: {model_name}")
        return pipe

    def _try_get_fomc_pipeline(self):
        for model_name in self.FOMC_CANDIDATES:
            try:
                return self._get_pipeline(model_name), model_name
            except Exception as exc:
                log(f"[Sentiment] Could not load model {model_name}: {type(exc).__name__}: {exc}")
        return None, None

    def _chunk(self, text: str, tokenizer) -> List[str]:
        sents = [s.strip() for s in str(text).replace("\n", " ").split(". ") if s.strip()]
        chunks, buf, buf_tokens = [], [], 0
        for s in sents:
            n = len(tokenizer.encode(s, add_special_tokens=False))
            if buf and buf_tokens + n > self.max_chunk_tokens:
                chunks.append(". ".join(buf) + ".")
                buf, buf_tokens = [], 0
            buf.append(s)
            buf_tokens += n
        if buf:
            chunks.append(". ".join(buf) + ".")
        return chunks or [str(text)[:2000]]

    @staticmethod
    def _score_from_labels(output: List[Dict[str, Any]], pos_keys: Tuple[str, ...], neg_keys: Tuple[str, ...]) -> float:
        d = {x["label"].lower(): float(x["score"]) for x in output}

        # Explicit labels
        pos = sum(d.get(k.lower(), 0.0) for k in pos_keys)
        neg = sum(d.get(k.lower(), 0.0) for k in neg_keys)

        # FOMC-RoBERTa common mapping: LABEL_1 = hawkish, LABEL_0 = dovish
        if pos == 0.0 and neg == 0.0 and ("label_1" in d or "label_0" in d):
            pos = d.get("label_1", 0.0)
            neg = d.get("label_0", 0.0)

        return float(pos - neg)

    def _score_doc(self, text: str, pipe, pos_keys: Tuple[str, ...], neg_keys: Tuple[str, ...]) -> float:
        tok = pipe.tokenizer
        chunks = self._chunk(text, tok)
        weights = [max(1, len(tok.encode(c, add_special_tokens=False))) for c in chunks]
        outs = pipe(chunks)
        scores = [self._score_from_labels(o, pos_keys, neg_keys) for o in outs]
        return float(np.average(scores, weights=weights))

    def score(self, statements: pd.DataFrame, text_col: str = "statement_text") -> pd.DataFrame:
        cache_candidates = [
            self.cache_dir / "mpsd_sentiment_v05_1.parquet",
            self.cache_dir / "mpsd_sentiment_v6.parquet",
            self.cache_dir / "mpsd_sentiment_v01.parquet",
        ]
        for cache_file in cache_candidates:
            if cache_file.exists():
                cached = pd.read_parquet(cache_file)
                if len(cached) == len(statements) and {"finbert_score", "sentiment_llm"}.issubset(cached.columns):
                    log(f"[Sentiment] Loaded cached scores from {cache_file.name}.")
                    out = statements.copy()
                    out["finbert_score"] = cached["finbert_score"].values
                    out["hawkish_score"] = cached.get("hawkish_score", pd.Series(np.nan, index=cached.index)).values
                    out["sentiment_llm"] = cached["sentiment_llm"].values
                    out["sentiment_model"] = cached.get("sentiment_model", pd.Series("cached", index=cached.index)).values
                    return out

        log("[Sentiment] No valid cache found. Scoring texts now. This may be slow on CPU.")
        pipe_fin = self._get_pipeline(self.FINBERT)
        pipe_fomc, fomc_name = self._try_get_fomc_pipeline()

        if pipe_fomc is None:
            log("[Sentiment] No FOMC model available. Continuing with FinBERT only; sentiment_llm=finbert_score.")

        finbert_scores, hawkish_scores, sentiment_llm = [], [], []
        n = len(statements)
        for i, text in enumerate(statements[text_col].fillna("").astype(str)):
            if i % 200 == 0:
                log(f"[Sentiment] {i}/{n}")
            try:
                fin = self._score_doc(text, pipe_fin, ("positive",), ("negative",))
            except Exception as exc:
                log(f"[Sentiment] FinBERT row {i} failed: {exc}")
                fin = np.nan
            if pipe_fomc is not None:
                try:
                    hawk = self._score_doc(text, pipe_fomc, ("hawkish", "label_1"), ("dovish", "label_0"))
                except Exception as exc:
                    log(f"[Sentiment] FOMC row {i} failed: {exc}")
                    hawk = np.nan
            else:
                hawk = np.nan
            finbert_scores.append(fin)
            hawkish_scores.append(hawk)
            sentiment_llm.append(hawk if np.isfinite(hawk) else fin)

        out = statements.copy()
        out["finbert_score"] = finbert_scores
        out["hawkish_score"] = hawkish_scores
        out["sentiment_llm"] = sentiment_llm
        out["sentiment_model"] = "fomc_roberta" if pipe_fomc is not None else "finbert_only"

        cache_file = self.cache_dir / "mpsd_sentiment_v6.parquet"
        out[["finbert_score", "hawkish_score", "sentiment_llm", "sentiment_model"]].to_parquet(cache_file, index=False)
        log(f"[Sentiment] Saved cache to {cache_file}")
        return out


# =============================================================================
# 4. HARVARD GROWTH LAB LOCAL LOADER
# =============================================================================

class HGLLoader:
    """Local loader for Harvard Growth Lab / Atlas ECI country-year panels."""

    ISO3_COL_CANDIDATES = (
        "iso3", "country_iso3", "country_code", "country_id", "location_code",
        "iso_alpha_3", "country", "code",
    )
    YEAR_COL_CANDIDATES = ("year", "yr")
    ECI_COL_CANDIDATES = ("eci", "complexity", "economic_complexity_index")
    COI_COL_CANDIDATES = ("coi", "complexity_outlook", "complexity_outlook_index")

    def __init__(self, hgl_root: str | Path):
        self.root = Path(hgl_root).expanduser().resolve()
        if not self.root.exists():
            raise FileNotFoundError(f"Harvard Growth Lab folder not found at {self.root}.")

    def _candidate_files(self) -> List[Path]:
        prefer = [
            "country_year_complexity.parquet",
            "country_complexity_rankings.csv",
            "rankings.csv",
            "eci_rankings.csv",
            "country_eci.csv",
            "country_complexity.csv",
        ]
        out: List[Path] = []
        for name in prefer:
            out.extend(self.root.rglob(name))

        patterns = ["*.csv", "*.csv.gz", "*.dta", "*.parquet", "*.parquet.gzip", "*.pq", "*.feather"]
        for pat in patterns:
            for f in self.root.rglob(pat):
                nm = f.name.lower()
                if ("eci" in nm or "complexity" in nm or "ranking" in nm) and f not in out:
                    out.append(f)
        return out

    @staticmethod
    def _read(path: Path) -> pd.DataFrame:
        name = path.name.lower()
        if name.endswith(".csv") or name.endswith(".csv.gz"):
            return pd.read_csv(path)
        if name.endswith(".dta"):
            return pd.read_stata(path)
        if name.endswith(".parquet") or name.endswith(".parquet.gzip") or name.endswith(".pq"):
            return pd.read_parquet(path)
        if name.endswith(".feather"):
            return pd.read_feather(path)
        raise ValueError(f"Unsupported file: {path}")

    @staticmethod
    def _pick(df: pd.DataFrame, options: Tuple[str, ...]) -> Optional[str]:
        cols = {c.lower(): c for c in df.columns}
        for opt in options:
            if opt in cols:
                return cols[opt]
        return None

    def load_eci(self) -> pd.DataFrame:
        cands = self._candidate_files()
        if not cands:
            log(f"[HGL] No ECI files found under {self.root}. Returning empty frame.")
            return pd.DataFrame(columns=["iso3", "year", "eci"])

        for f in cands:
            try:
                df = self._read(f)
            except Exception as exc:
                log(f"[HGL] Could not read {f.name}: {exc}")
                continue

            iso_c = self._pick(df, self.ISO3_COL_CANDIDATES)
            year_c = self._pick(df, self.YEAR_COL_CANDIDATES)
            eci_c = self._pick(df, self.ECI_COL_CANDIDATES)
            if not (iso_c and year_c and eci_c):
                continue

            coi_c = self._pick(df, self.COI_COL_CANDIDATES)
            keep = [iso_c, year_c, eci_c] + ([coi_c] if coi_c else [])
            out = df[keep].rename(
                columns={
                    iso_c: "iso3",
                    year_c: "year",
                    eci_c: "eci",
                    **({coi_c: "coi"} if coi_c else {}),
                }
            )
            out["iso3"] = out["iso3"].astype(str).str.upper().str.strip()
            out["year"] = pd.to_numeric(out["year"], errors="coerce").astype("Int64")
            out["eci"] = pd.to_numeric(out["eci"], errors="coerce")
            if "coi" in out.columns:
                out["coi"] = pd.to_numeric(out["coi"], errors="coerce")
            out = out.dropna(subset=["iso3", "year", "eci"]).copy()
            out["year"] = out["year"].astype(int)
            log(
                f"[HGL] Loaded ECI panel from {f.name}: "
                f"{out['iso3'].nunique()} countries, {out['year'].min()}-{out['year'].max()}, "
                f"{len(out)} rows."
            )
            return out.reset_index(drop=True)

        log(f"[HGL] Found {len(cands)} candidates but no usable ECI schema. Returning empty frame.")
        return pd.DataFrame(columns=["iso3", "year", "eci"])


def load_external_data(cfg: DataConfig, paths: OutputPaths) -> Dict[str, pd.DataFrame]:
    """Load local external data only. No external downloads unless explicitly enabled."""
    log("\n--- Stage 3: External/local data ---")

    hgl = HGLLoader(cfg.hgl_root)
    eci = hgl.load_eci()

    crises = pd.DataFrame(columns=["iso3", "year", "banking_crisis", "currency_crisis", "sovereign_default"])
    crisis_path = Path(cfg.crisis_path)
    if crisis_path.exists():
        try:
            crises = pd.read_csv(crisis_path)
            log(f"[Crises] Loaded local crisis file: {crisis_path}")
        except Exception as exc:
            log(f"[Crises] Could not read local crisis file: {exc}")
    else:
        log(f"[Crises] Local file not found. Continuing without external crisis labels: {crisis_path}")

    # Placeholder frames. V6 does not require BIS/FRED/WGI.
    bis = pd.DataFrame()
    fred = pd.DataFrame()
    wgi = pd.DataFrame(columns=["iso3", "year"])

    ext = {"eci": eci, "crises": crises, "bis": bis, "fred": fred, "wgi": wgi}
    for k, v in ext.items():
        if isinstance(v, pd.DataFrame) and not v.empty:
            v.to_parquet(paths.data_dir / f"external_{k}.parquet", index=False)
            v.to_parquet(paths.legacy_work_dir / f"external_{k}.parquet", index=False)
    return ext


# =============================================================================
# 5. CORRECTED TONE NETWORK BUILDER
# =============================================================================

class ToneNetworkBuilder:
    """
    Corrected V6 tone-network builder.

    Transfer entropy is estimated as:
        TE X -> Y = I(Y_t ; X_{t-lag} | Y_{t-lag})

    Edges are filtered by a within-window quantile to retain a sparse network.
    With edge_quantile=0.90, the graph keeps approximately the strongest 10%
    of candidate directed dependencies in each rolling window.
    """

    def __init__(
        self,
        mpsd_df: pd.DataFrame,
        window_months: int = 48,
        max_lag: int = 1,
        alpha: float = 0.05,
        method: str = "transfer_entropy",
        edge_quantile: float = 0.90,
        min_edge_weight: float = 1e-8,
        min_obs: int = 30,
    ):
        self.df = ensure_statement_columns(mpsd_df)
        self.window = window_months
        self.lag = max_lag
        self.alpha = alpha
        self.method = method
        self.edge_quantile = edge_quantile
        self.min_edge_weight = min_edge_weight
        self.min_obs = min_obs

    def sentiment_panel(self) -> pd.DataFrame:
        s = (
            self.df.groupby(["country_iso3", "year_month"])["sentiment_llm"]
            .mean()
            .unstack("country_iso3")
        )
        s.index = s.index.to_timestamp()
        s = s.sort_index().asfreq("MS")
        return s.interpolate(limit=3)

    @staticmethod
    def _discretize_quantile(a: np.ndarray, bins: int = 3) -> np.ndarray:
        a = np.asarray(a, float)
        if len(a) == 0 or np.nanstd(a) == 0:
            return np.zeros(len(a), dtype=int)
        qs = np.quantile(a, np.linspace(0, 1, bins + 1)[1:-1])
        qs = np.unique(qs)
        if len(qs) == 0:
            return np.zeros(len(a), dtype=int)
        return np.digitize(a, qs).astype(int)

    @classmethod
    def transfer_entropy(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        lag: int = 1,
        bins: int = 3,
        min_obs: int = 30,
    ) -> float:
        x, y = np.asarray(x, float), np.asarray(y, float)
        mask = ~(np.isnan(x) | np.isnan(y))
        x, y = x[mask], y[mask]

        if len(x) < min_obs or len(y) < min_obs:
            return 0.0
        if np.nanstd(x) == 0 or np.nanstd(y) == 0:
            return 0.0
        if lag < 1 or len(x) <= lag + 2:
            return 0.0

        xd = cls._discretize_quantile(x, bins=bins)
        yd = cls._discretize_quantile(y, bins=bins)

        x_lag = xd[:-lag]
        y_lag = yd[:-lag]
        y_now = yd[lag:]
        n = len(y_now)
        if n <= 0:
            return 0.0

        c_yxy = Counter(zip(y_now, y_lag, x_lag))
        c_yx = Counter(zip(y_lag, x_lag))
        c_yy = Counter(zip(y_now, y_lag))
        c_y = Counter(y_lag)

        te = 0.0
        for (yn, yl, xl), cnt in c_yxy.items():
            p_joint = cnt / n
            p_yn_given_yl_xl = cnt / c_yx[(yl, xl)]
            p_yn_given_yl = c_yy[(yn, yl)] / c_y[yl]
            te += p_joint * np.log((p_yn_given_yl_xl + 1e-12) / (p_yn_given_yl + 1e-12))

        return float(max(te, 0.0))

    def granger_weight(self, x: np.ndarray, y: np.ndarray) -> float:
        try:
            xy = np.column_stack([y, x])
            if np.isnan(xy).any() or xy.shape[0] < self.min_obs:
                return 0.0
            res = grangercausalitytests(xy, maxlag=self.lag, verbose=False)
            f_stat, p_val, *_ = res[self.lag][0]["ssr_ftest"]
            return float(f_stat) if p_val < self.alpha else 0.0
        except Exception:
            return 0.0

    def build_network(self, window: pd.DataFrame) -> nx.DiGraph:
        countries = window.columns.tolist()
        G = nx.DiGraph()
        G.add_nodes_from(countries)
        candidate_edges: List[Tuple[str, str, float]] = []

        for src in countries:
            for tgt in countries:
                if src == tgt:
                    continue
                if self.method == "transfer_entropy":
                    w = self.transfer_entropy(
                        window[src].values,
                        window[tgt].values,
                        lag=self.lag,
                        bins=3,
                        min_obs=self.min_obs,
                    )
                else:
                    w = self.granger_weight(window[src].values, window[tgt].values)

                if np.isfinite(w) and w > self.min_edge_weight:
                    candidate_edges.append((src, tgt, float(w)))

        if not candidate_edges:
            return G

        weights = np.array([w for _, _, w in candidate_edges], dtype=float)
        if self.method == "transfer_entropy" and 0 < self.edge_quantile < 1:
            threshold = float(np.quantile(weights, self.edge_quantile))
        else:
            threshold = self.min_edge_weight

        for src, tgt, w in candidate_edges:
            if w >= threshold:
                G.add_edge(src, tgt, weight=w)

        return G

    def rolling(self) -> Dict[pd.Timestamp, nx.DiGraph]:
        panel = self.sentiment_panel()
        nets: Dict[pd.Timestamp, nx.DiGraph] = {}

        for end in range(self.window, len(panel)):
            sl = panel.iloc[end - self.window:end].dropna(
                axis=1,
                thresh=int(0.8 * self.window),
            )
            if sl.shape[1] < 5:
                continue
            nets[panel.index[end]] = self.build_network(sl)

        return nets


# =============================================================================
# 6. NETWORK GEOMETRY AND DIAGNOSTICS
# =============================================================================

class NetworkGeometry:
    """Forman-Ricci curvature and spectral indicators."""

    @staticmethod
    def forman_ricci_edge(G: nx.DiGraph, u: str, v: str) -> float:
        w_uv = float(G[u][v].get("weight", 1.0))
        if w_uv <= 0:
            return np.nan

        out_u = list(G.successors(u))
        out_v = list(G.successors(v))

        wu = sum(float(G[u][nb].get("weight", 1.0)) for nb in out_u) or 1.0
        wv = sum(float(G[v][nb].get("weight", 1.0)) for nb in out_v) or 1.0

        term_main = (1.0 / np.sqrt(w_uv * wu)) + (1.0 / np.sqrt(w_uv * wv))
        term_u = sum(
            1.0 / np.sqrt(w_uv * float(G[u][nb].get("weight", 1.0)))
            for nb in out_u if nb != v
        )
        term_v = sum(
            1.0 / np.sqrt(w_uv * float(G[v][nb].get("weight", 1.0)))
            for nb in out_v if nb != u
        )
        return float(w_uv * (term_main - term_u - term_v))

    @classmethod
    def curvature_stats(cls, G: nx.DiGraph) -> Dict[str, float]:
        if G.number_of_edges() == 0:
            return {
                "mean_curv": np.nan,
                "std_curv": np.nan,
                "min_curv": np.nan,
                "neg_curv_share": np.nan,
            }
        curvs = np.array([cls.forman_ricci_edge(G, u, v) for u, v in G.edges()], dtype=float)
        curvs = curvs[np.isfinite(curvs)]
        if len(curvs) == 0:
            return {
                "mean_curv": np.nan,
                "std_curv": np.nan,
                "min_curv": np.nan,
                "neg_curv_share": np.nan,
            }
        return {
            "mean_curv": float(np.mean(curvs)),
            "std_curv": float(np.std(curvs)),
            "min_curv": float(np.min(curvs)),
            "neg_curv_share": float((curvs < 0).mean()),
        }

    @staticmethod
    def spectral_radius(G: nx.DiGraph) -> float:
        if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
            return 0.0
        A = nx.to_numpy_array(G, weight="weight")
        return float(np.max(np.abs(eigvals(A))).real)

    @staticmethod
    def algebraic_connectivity(G: nx.DiGraph) -> float:
        UG = G.to_undirected()
        if UG.number_of_nodes() < 2 or UG.number_of_edges() == 0:
            return 0.0
        L = nx.laplacian_matrix(UG, weight="weight").toarray()
        eigs = np.sort(np.linalg.eigvalsh(L))
        return float(max(eigs[1], 0.0)) if len(eigs) > 1 else 0.0

    @classmethod
    def to_panel(cls, networks: Dict[pd.Timestamp, nx.DiGraph]) -> pd.DataFrame:
        rows = []
        for dt, G in networks.items():
            row = {"date": pd.Timestamp(dt)}
            row.update(cls.curvature_stats(G))
            row["spectral_radius"] = cls.spectral_radius(G)
            row["alg_connectivity"] = cls.algebraic_connectivity(G)
            rows.append(row)
        return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def build_network_diagnostics(networks: Dict[pd.Timestamp, nx.DiGraph]) -> pd.DataFrame:
    rows = []
    for dt, G in networks.items():
        n = G.number_of_nodes()
        e = G.number_of_edges()
        if n > 0:
            comps = list(nx.weakly_connected_components(G)) if e > 0 else [{node} for node in G.nodes()]
            largest_share = max(len(c) for c in comps) / n if comps else np.nan
            weak_components = len(comps)
        else:
            largest_share = np.nan
            weak_components = np.nan
        rows.append(
            {
                "date": pd.Timestamp(dt),
                "nodes": n,
                "edges": e,
                "density": nx.density(G) if n > 1 else np.nan,
                "weak_components": weak_components,
                "largest_component_share": largest_share,
            }
        )
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def validate_geometry(geom: pd.DataFrame, diag: pd.DataFrame) -> bool:
    if geom.empty or diag.empty:
        return False
    if "mean_curv" not in geom.columns or geom["mean_curv"].notna().sum() == 0:
        return False
    if "edges" not in diag.columns or (diag["edges"] > 0).sum() == 0:
        return False
    if geom["spectral_radius"].fillna(0).max() <= 0:
        return False
    return True


# =============================================================================
# 7. LOAD OR CREATE STAGED DATA
# =============================================================================

def find_existing_sentimented_statements(cfg: DataConfig, paths: OutputPaths) -> Optional[Path]:
    candidates = [
        paths.data_dir / "01_mpsd_statements_with_sentiment.parquet",
        paths.legacy_work_dir / "01_mpsd_statements_with_sentiment.parquet",
        Path(cfg.hgl_root) / "outputs" / "communication_curvature_v5" / "01_mpsd_statements_with_sentiment.parquet",
        Path(cfg.hgl_root) / "outputs" / "communication_curvature_v5" / "01_mpsd_statements_with_sentiment(1).parquet",
        Path.cwd() / "01_mpsd_statements_with_sentiment.parquet",
    ]
    for p in candidates:
        if p.exists():
            try:
                test = pd.read_parquet(p, columns=None)
                if {"country_iso3", "date", "statement_text", "sentiment_llm"}.issubset(test.columns):
                    return p
            except Exception:
                continue
    return None


def load_or_create_statements(cfg: DataConfig, paths: OutputPaths) -> pd.DataFrame:
    log("\n--- Stage 1-2: Statements and sentiment ---")

    if not cfg.force_rescore_sentiment:
        p = find_existing_sentimented_statements(cfg, paths)
        if p is not None:
            log(f"[Statements] Loading existing sentimented statements from: {p}")
            df = pd.read_parquet(p)
            df = ensure_statement_columns(df)
            log(f"[Statements] Loaded {df.shape[0]} rows and {df.shape[1]} columns.")
            return df

    loader = MPSDLoader(cfg.mpsd_root)
    df = loader.load()
    scorer = SentimentScorer(cfg.cache_dir, batch_size=cfg.sentiment_batch, use_gpu=cfg.use_gpu)
    df = scorer.score(df)
    df = ensure_statement_columns(df)
    log(f"[Statements] Created sentimented statements: {df.shape}")
    return df


def network_candidate_paths(cfg: DataConfig, paths: OutputPaths) -> List[Tuple[Path, Path, Path]]:
    """Return candidate triples: geom, diag, networks."""
    candidates = [
        (
            paths.data_dir / "02_tone_network_geometry_w48_v6.parquet",
            paths.data_dir / "04_network_diagnostics_w48_v6.parquet",
            paths.data_dir / "03_rolling_tone_networks_w48_v6.pkl",
        ),
        (
            paths.legacy_work_dir / "02_tone_network_geometry_w48_v6.parquet",
            paths.legacy_work_dir / "04_network_diagnostics_w48_v6.parquet",
            paths.legacy_work_dir / "03_rolling_tone_networks_w48_v6.pkl",
        ),
        (
            Path(cfg.hgl_root) / "outputs" / "communication_curvature_v5" / "02_tone_network_geometry_w48.parquet",
            Path(cfg.hgl_root) / "outputs" / "communication_curvature_v5" / "05_network_diagnostics_w48.parquet",
            Path(cfg.hgl_root) / "outputs" / "communication_curvature_v5" / "04_rolling_tone_networks_w48.pkl",
        ),
        (
            Path(cfg.hgl_root) / "outputs" / "communication_curvature_v5" / "02_tone_network_geometry_w48_v52.parquet",
            Path(cfg.hgl_root) / "outputs" / "communication_curvature_v5" / "05_network_diagnostics_w48.parquet",
            Path(cfg.hgl_root) / "outputs" / "communication_curvature_v5" / "04_rolling_tone_networks_w48_v52.pkl",
        ),
    ]
    return candidates


def load_or_build_networks(cfg: DataConfig, paths: OutputPaths, statements: pd.DataFrame) -> Tuple[Dict[pd.Timestamp, nx.DiGraph], pd.DataFrame, pd.DataFrame]:
    log("\n--- Stage 4: Tone networks and geometry ---")

    if not cfg.force_rebuild_networks:
        for geom_p, diag_p, net_p in network_candidate_paths(cfg, paths):
            if geom_p.exists() and net_p.exists():
                try:
                    geom = pd.read_parquet(geom_p)
                    geom["date"] = pd.to_datetime(geom["date"])
                    with open(net_p, "rb") as f:
                        nets = pickle.load(f)
                    diag = pd.read_parquet(diag_p) if diag_p.exists() else build_network_diagnostics(nets)
                    diag["date"] = pd.to_datetime(diag["date"])
                    if validate_geometry(geom, diag):
                        log(f"[Networks] Loaded valid existing geometry from {geom_p}")
                        log(f"[Networks] Loaded valid existing networks from {net_p}")
                        return nets, geom, diag
                    else:
                        log(f"[Networks] Existing files found but failed validation: {geom_p}")
                except Exception as exc:
                    log(f"[Networks] Could not load candidate {geom_p.name}: {exc}")

    log("[Networks] Building corrected rolling tone networks.")
    tnb = ToneNetworkBuilder(
        statements,
        window_months=cfg.window_months,
        max_lag=cfg.max_lag,
        alpha=0.05,
        method=cfg.method,
        edge_quantile=cfg.edge_quantile,
        min_obs=cfg.min_obs,
    )
    nets = tnb.rolling()
    geom = NetworkGeometry.to_panel(nets)
    diag = build_network_diagnostics(nets)

    edge_counts = diag["edges"].values if not diag.empty else []
    if len(edge_counts):
        log(
            f"[Networks] Built {len(nets)} rolling tone networks. "
            f"Edges avg={np.mean(edge_counts):.1f}, min={np.min(edge_counts)}, "
            f"max={np.max(edge_counts)}, nonzero={(diag['edges'] > 0).sum()}. "
            f"Geometry panel: {geom.shape}."
        )
    else:
        log("[Networks] No rolling networks were built.")

    # Save to both requested run folder and hgl working folder
    for base in [paths.data_dir, paths.legacy_work_dir]:
        geom.to_parquet(base / "02_tone_network_geometry_w48_v6.parquet", index=False)
        diag.to_parquet(base / "04_network_diagnostics_w48_v6.parquet", index=False)
        with open(base / "03_rolling_tone_networks_w48_v6.pkl", "wb") as f:
            pickle.dump(nets, f)

    return nets, geom, diag


# =============================================================================
# 8. PANEL CONSTRUCTION AND TONE EVENTS
# =============================================================================

def build_panel(
    statements: pd.DataFrame,
    geom: pd.DataFrame,
    diag: pd.DataFrame,
    ext: Dict[str, pd.DataFrame],
    cfg: DataConfig,
) -> pd.DataFrame:
    log("\n--- Stage 5: Build country-month panel and tone-avalanche events ---")

    statements = ensure_statement_columns(statements)
    geom = geom.copy()
    geom["date"] = pd.to_datetime(geom["date"])
    diag = diag.copy()
    diag["date"] = pd.to_datetime(diag["date"])

    sent = (
        statements.groupby(["country_iso3", "year_month"])
        .agg(
            sentiment_llm=("sentiment_llm", "mean"),
            finbert_score=("finbert_score", "mean"),
            n_statements=("statement_text", "size"),
            avg_word_count=("word_count", "mean"),
        )
        .reset_index()
        .rename(columns={"country_iso3": "iso3"})
    )
    sent["date"] = sent["year_month"].dt.to_timestamp()
    sent["year"] = sent["date"].dt.year
    sent["month"] = sent["date"].dt.month

    panel = sent.merge(geom, on="date", how="left")
    panel = panel.merge(diag, on="date", how="left")

    eci = ext.get("eci", pd.DataFrame())
    if isinstance(eci, pd.DataFrame) and not eci.empty:
        eci = eci.copy()
        eci["iso3"] = eci["iso3"].astype(str).str.upper().str.strip()
        eci["year"] = pd.to_numeric(eci["year"], errors="coerce").astype("Int64")
        eci = eci.dropna(subset=["iso3", "year"]).copy()
        eci["year"] = eci["year"].astype(int)
        panel = panel.merge(eci, on=["iso3", "year"], how="left")

    # Optional crisis labels, if available
    crises = ext.get("crises", pd.DataFrame())
    if isinstance(crises, pd.DataFrame) and not crises.empty and {"iso3", "year"}.issubset(crises.columns):
        crises = crises.copy()
        crises["iso3"] = crises["iso3"].astype(str).str.upper().str.strip()
        crises["year"] = pd.to_numeric(crises["year"], errors="coerce")
        crisis_cols = [c for c in ["banking_crisis", "currency_crisis", "sovereign_default"] if c in crises.columns]
        if crisis_cols:
            crises["any_external_crisis"] = crises[crisis_cols].max(axis=1)
            panel = panel.merge(crises[["iso3", "year", "any_external_crisis"]], on=["iso3", "year"], how="left")
    if "any_external_crisis" not in panel.columns:
        panel["any_external_crisis"] = np.nan

    # Country-specific tone normalization
    g = panel.groupby("iso3")["sentiment_llm"]
    panel["tone_mean_country"] = g.transform("mean")
    panel["tone_sd_country"] = g.transform("std")
    panel["tone_z"] = (panel["sentiment_llm"] - panel["tone_mean_country"]) / panel["tone_sd_country"].replace(0, np.nan)

    # Tone-avalanche events
    for th in cfg.tone_thresholds:
        tag = str(th).replace(".", "")
        panel[f"tone_event_{tag}"] = (panel["tone_z"].abs() > th).fillna(False).astype(int)
        panel[f"tone_event_pos_{tag}"] = (panel["tone_z"] > th).fillna(False).astype(int)
        panel[f"tone_event_neg_{tag}"] = (panel["tone_z"] < -th).fillna(False).astype(int)

    # Main aliases for convenience
    panel["tone_event_15"] = panel.get("tone_event_15", (panel["tone_z"].abs() > 1.5).astype(int))
    panel["tone_event_20"] = panel.get("tone_event_20", (panel["tone_z"].abs() > 2.0).astype(int))

    # Mature-network sample indicator
    panel["mature_network"] = (
        (panel["nodes"] >= cfg.mature_min_nodes)
        & (panel["largest_component_share"] >= cfg.mature_min_largest_component_share)
    ).fillna(False).astype(int)

    # Controls and lags
    dm_iso3 = [
        "USA", "GBR", "JPN", "DEU", "FRA", "ITA", "ESP", "CAN", "AUS", "NZL",
        "CHE", "SWE", "NOR", "DNK", "FIN", "NLD", "BEL", "AUT", "IRL", "PRT",
    ]
    panel["is_em"] = (~panel["iso3"].isin(dm_iso3)).astype(int)

    panel = panel.sort_values(["iso3", "date"]).reset_index(drop=True)
    panel["t_month"] = panel.groupby("iso3").cumcount() + 1

    lag_cols = [
        "sentiment_llm", "tone_z", "mean_curv", "std_curv", "min_curv",
        "neg_curv_share", "spectral_radius", "alg_connectivity", "density",
        "nodes", "edges", "largest_component_share", "eci",
    ]
    for c in lag_cols:
        if c in panel.columns:
            panel[f"{c}_l1"] = panel.groupby("iso3")[c].shift(1)

    # First-event representation for survival-style checks
    for event_col in ["tone_event_15", "tone_event_20"]:
        first_dates = (
            panel.loc[panel[event_col] == 1]
            .groupby("iso3")["date"]
            .min()
            .rename(f"first_{event_col}_date")
        )
        panel = panel.merge(first_dates, on="iso3", how="left")
        panel[f"first_{event_col}"] = (panel["date"] == panel[f"first_{event_col}_date"]).fillna(False).astype(int)
        panel[f"post_first_{event_col}"] = (
            panel[f"first_{event_col}_date"].notna() & (panel["date"] > panel[f"first_{event_col}_date"])
        ).astype(int)

    log(f"[Panel] Shape: {panel.shape}")
    for event_col in ["tone_event_15", "tone_event_20"]:
        if event_col in panel.columns:
            log(f"[Panel] {event_col}: {int(panel[event_col].sum())} events")

    return panel


# =============================================================================
# 9. TABLES
# =============================================================================

def summarize_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return pd.DataFrame()
    return df[cols].describe(percentiles=[0.25, 0.5, 0.75]).T


def export_tables(
    statements: pd.DataFrame,
    geom: pd.DataFrame,
    diag: pd.DataFrame,
    panel: pd.DataFrame,
    paths: OutputPaths,
) -> Dict[str, pd.DataFrame]:
    log("\n--- Stage 6: Export tables ---")

    tables: Dict[str, pd.DataFrame] = {}

    # Table 1: Statement summary by country
    t1 = (
        statements.groupby("country_iso3")
        .agg(
            n_statements=("statement_text", "size"),
            first_date=("date", "min"),
            last_date=("date", "max"),
            mean_sentiment=("sentiment_llm", "mean"),
            sd_sentiment=("sentiment_llm", "std"),
            mean_word_count=("word_count", "mean"),
        )
        .sort_values("n_statements", ascending=False)
    )
    t1["first_date"] = t1["first_date"].dt.date.astype(str)
    t1["last_date"] = t1["last_date"].dt.date.astype(str)
    tables["table_01_statement_summary_by_country"] = t1

    # Table 2: Network diagnostics summary
    t2 = summarize_numeric(diag, ["nodes", "edges", "density", "weak_components", "largest_component_share"])
    tables["table_02_network_diagnostics_summary"] = t2

    # Table 3: Geometry summary
    t3 = summarize_numeric(
        geom,
        ["mean_curv", "std_curv", "min_curv", "neg_curv_share", "spectral_radius", "alg_connectivity"],
    )
    tables["table_03_geometry_summary"] = t3

    # Table 4: Tone event counts
    event_cols = [c for c in panel.columns if c.startswith("tone_event_") and not c.startswith("tone_event_pos") and not c.startswith("tone_event_neg")]
    rows = []
    for c in sorted(event_cols):
        rows.append(
            {
                "event": c,
                "count": int(panel[c].sum()),
                "rate": float(panel[c].mean()),
                "countries_with_event": int(panel.loc[panel[c] == 1, "iso3"].nunique()),
            }
        )
    t4 = pd.DataFrame(rows).set_index("event")
    tables["table_04_tone_event_counts"] = t4

    # Table 5: Mature vs full sample summary
    core_cols = [
        "sentiment_llm", "tone_z", "mean_curv", "min_curv", "neg_curv_share",
        "spectral_radius", "alg_connectivity", "nodes", "edges", "density",
        "largest_component_share", "tone_event_15", "tone_event_20", "eci",
    ]
    t5_full = summarize_numeric(panel, core_cols)
    t5_mature = summarize_numeric(panel[panel["mature_network"] == 1], core_cols)
    t5 = pd.concat({"full": t5_full, "mature": t5_mature}, names=["sample", "variable"])
    tables["table_05_panel_summary_full_vs_mature"] = t5

    # Table 6: Correlation matrix among geometry and event rate
    monthly = (
        panel.groupby("date")
        .agg(
            event_rate_15=("tone_event_15", "mean"),
            event_rate_20=("tone_event_20", "mean"),
            mean_tone=("sentiment_llm", "mean"),
            mean_abs_tone_z=("tone_z", lambda x: np.nanmean(np.abs(x))),
            mean_curv=("mean_curv", "first"),
            min_curv=("min_curv", "first"),
            neg_curv_share=("neg_curv_share", "first"),
            spectral_radius=("spectral_radius", "first"),
            alg_connectivity=("alg_connectivity", "first"),
            nodes=("nodes", "first"),
            edges=("edges", "first"),
            density=("density", "first"),
        )
        .reset_index()
    )
    corr_cols = [c for c in monthly.columns if c != "date"]
    t6 = monthly[corr_cols].corr()
    tables["table_06_monthly_correlation_matrix"] = t6

    # Save all tables
    for name, tab in tables.items():
        csv_path = paths.tables_dir / f"{name}.csv"
        latex_path = paths.tables_dir / f"{name}.tex"
        save_csv_and_latex(tab, csv_path, latex_path)
        log(f"[Tables] Saved {name}")

    # Also save monthly summary for plotting/model checks
    monthly.to_parquet(paths.data_dir / "05_monthly_geometry_event_summary.parquet", index=False)
    monthly.to_csv(paths.tables_dir / "table_07_monthly_geometry_event_summary.csv", index=False)

    return tables


# =============================================================================
# 10. FIGURES
# =============================================================================

def _save_fig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    log(f"[Plots] Saved {path.name}")


def export_figures(geom: pd.DataFrame, diag: pd.DataFrame, panel: pd.DataFrame, paths: OutputPaths) -> None:
    log("\n--- Stage 7: Export figures ---")

    geom = geom.copy().sort_values("date")
    diag = diag.copy().sort_values("date")

    monthly = (
        panel.groupby("date")
        .agg(
            event_rate_15=("tone_event_15", "mean"),
            event_rate_20=("tone_event_20", "mean"),
            mean_abs_tone_z=("tone_z", lambda x: np.nanmean(np.abs(x))),
            mean_tone=("sentiment_llm", "mean"),
            mean_curv=("mean_curv", "first"),
            min_curv=("min_curv", "first"),
            neg_curv_share=("neg_curv_share", "first"),
            spectral_radius=("spectral_radius", "first"),
            nodes=("nodes", "first"),
            edges=("edges", "first"),
            density=("density", "first"),
            largest_component_share=("largest_component_share", "first"),
        )
        .reset_index()
        .sort_values("date")
    )

    # Figure 1: Mean curvature
    plt.figure(figsize=(10, 5))
    plt.plot(geom["date"], geom["mean_curv"], linewidth=1.8)
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.title("Mean Forman-Ricci Curvature of the Central-Bank Tone Network")
    plt.xlabel("Date")
    plt.ylabel("Mean curvature")
    _save_fig(paths.plots_dir / "fig_01_mean_curvature_timeseries.png")

    # Figure 2: Negative curvature share
    plt.figure(figsize=(10, 5))
    plt.plot(geom["date"], geom["neg_curv_share"], linewidth=1.8)
    plt.title("Share of Negative-Curvature Edges")
    plt.xlabel("Date")
    plt.ylabel("Negative curvature share")
    _save_fig(paths.plots_dir / "fig_02_negative_curvature_share.png")

    # Figure 3: Spectral radius
    plt.figure(figsize=(10, 5))
    plt.plot(geom["date"], geom["spectral_radius"], linewidth=1.8)
    plt.title("Spectral Radius of the Tone-Transmission Network")
    plt.xlabel("Date")
    plt.ylabel("Spectral radius")
    _save_fig(paths.plots_dir / "fig_03_spectral_radius.png")

    # Figure 4: nodes and edges
    plt.figure(figsize=(10, 5))
    plt.plot(diag["date"], diag["nodes"], label="Nodes", linewidth=1.8)
    plt.plot(diag["date"], diag["edges"], label="Edges", linewidth=1.8)
    plt.title("Network Size over Time")
    plt.xlabel("Date")
    plt.ylabel("Count")
    plt.legend()
    _save_fig(paths.plots_dir / "fig_04_network_nodes_edges.png")

    # Figure 5: density and largest component
    plt.figure(figsize=(10, 5))
    plt.plot(diag["date"], diag["density"], label="Density", linewidth=1.8)
    plt.plot(diag["date"], diag["largest_component_share"], label="Largest component share", linewidth=1.8)
    plt.title("Network Sparsity and Component Structure")
    plt.xlabel("Date")
    plt.ylabel("Share")
    plt.legend()
    _save_fig(paths.plots_dir / "fig_05_density_largest_component.png")

    # Figure 6: tone event rates
    plt.figure(figsize=(10, 5))
    plt.plot(monthly["date"], monthly["event_rate_15"], label="|z| > 1.5", linewidth=1.8)
    plt.plot(monthly["date"], monthly["event_rate_20"], label="|z| > 2.0", linewidth=1.8)
    plt.title("Monthly Tone-Avalanche Event Rate")
    plt.xlabel("Date")
    plt.ylabel("Event share across central banks")
    plt.legend()
    _save_fig(paths.plots_dir / "fig_06_tone_event_rate.png")

    # Figure 7: curvature vs event rate
    plt.figure(figsize=(7, 5))
    plt.scatter(monthly["mean_curv"], monthly["event_rate_15"], alpha=0.7)
    plt.title("Mean Curvature and Tone-Avalanche Event Rate")
    plt.xlabel("Mean curvature")
    plt.ylabel("Event rate, |z| > 1.5")
    _save_fig(paths.plots_dir / "fig_07_curvature_vs_event_rate.png")

    # Figure 8: spectral radius vs event rate
    plt.figure(figsize=(7, 5))
    plt.scatter(monthly["spectral_radius"], monthly["event_rate_15"], alpha=0.7)
    plt.title("Spectral Radius and Tone-Avalanche Event Rate")
    plt.xlabel("Spectral radius")
    plt.ylabel("Event rate, |z| > 1.5")
    _save_fig(paths.plots_dir / "fig_08_spectral_radius_vs_event_rate.png")

    # Figure 9: correlation heatmap using matplotlib defaults
    corr_cols = [
        "event_rate_15", "event_rate_20", "mean_abs_tone_z", "mean_curv",
        "min_curv", "neg_curv_share", "spectral_radius", "nodes", "edges",
        "density", "largest_component_share",
    ]
    corr = monthly[corr_cols].corr()
    plt.figure(figsize=(9, 8))
    plt.imshow(corr, aspect="auto")
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(corr_cols)), corr_cols, rotation=90)
    plt.yticks(range(len(corr_cols)), corr_cols)
    plt.title("Correlation Matrix: Geometry, Network Structure, and Tone Events")
    _save_fig(paths.plots_dir / "fig_09_correlation_heatmap.png")


# =============================================================================
# 11. MODELS
# =============================================================================

def zscore_series(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(skipna=True)
    if not np.isfinite(sd) or sd == 0:
        return s * np.nan
    return (s - s.mean(skipna=True)) / sd


def prepare_model_df(panel: pd.DataFrame, mature_only: bool = False) -> pd.DataFrame:
    df = panel.copy()
    if mature_only:
        df = df[df["mature_network"] == 1].copy()

    covs = ["mean_curv", "min_curv", "neg_curv_share", "spectral_radius", "alg_connectivity", "eci", "is_em"]
    for c in covs:
        if c in df.columns:
            df[f"z_{c}"] = zscore_series(df[c]) if c != "is_em" else df[c]

    keep = ["iso3", "date", "year", "tone_event_15", "tone_event_20", "mature_network"] + [f"z_{c}" for c in covs if f"z_{c}" in df.columns]
    df = df[keep].dropna()
    return df


def fit_lpm(df: pd.DataFrame, y: str, formula_rhs: str) -> Optional[pd.DataFrame]:
    try:
        formula = f"{y} ~ {formula_rhs}"
        model = smf.ols(formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["iso3"]})
        out = model.summary2().tables[1]
        out["model"] = "LPM_clustered"
        out["nobs"] = int(model.nobs)
        out["r2"] = float(model.rsquared)
        return out
    except Exception as exc:
        log(f"[Models] LPM failed for {y}: {exc}")
        return None


def fit_logit(df: pd.DataFrame, y: str, formula_rhs: str) -> Optional[pd.DataFrame]:
    try:
        formula = f"{y} ~ {formula_rhs}"
        model = smf.glm(formula, data=df, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": df["iso3"]}, maxiter=200
        )
        out = model.summary2().tables[1]
        out["model"] = "GLM_binomial_clustered"
        out["nobs"] = int(model.nobs)
        out["pseudo_r2"] = np.nan
        return out
    except Exception as exc:
        log(f"[Models] Logit/GLM failed for {y}: {exc}")
        return None


def export_models(panel: pd.DataFrame, paths: OutputPaths) -> Dict[str, pd.DataFrame]:
    log("\n--- Stage 8: Estimate baseline models ---")

    results: Dict[str, pd.DataFrame] = {}

    # Baseline formula. No month FE because geometry is monthly-global.
    rhs_terms = [
        "z_mean_curv", "z_neg_curv_share", "z_spectral_radius", "z_alg_connectivity", "z_eci", "z_is_em"
    ]
    formula_rhs = " + ".join(rhs_terms)

    for mature_only in [False, True]:
        sample_name = "mature" if mature_only else "full"
        df = prepare_model_df(panel, mature_only=mature_only)
        if df.empty:
            log(f"[Models] Empty model dataframe for {sample_name} sample.")
            continue

        for y in ["tone_event_15", "tone_event_20"]:
            if df[y].sum() < 10:
                log(f"[Models] Skipping {sample_name}/{y}: too few events.")
                continue

            lpm = fit_lpm(df, y, formula_rhs)
            if lpm is not None:
                name = f"model_lpm_{sample_name}_{y}"
                results[name] = lpm
                save_csv_and_latex(lpm, paths.models_dir / f"{name}.csv", paths.models_dir / f"{name}.tex")
                log(f"[Models] Saved {name}")

            glm = fit_logit(df, y, formula_rhs)
            if glm is not None:
                name = f"model_glm_{sample_name}_{y}"
                results[name] = glm
                save_csv_and_latex(glm, paths.models_dir / f"{name}.csv", paths.models_dir / f"{name}.tex")
                log(f"[Models] Saved {name}")

    # Optional survival-style first-event Cox model
    try:
        from lifelines import CoxPHFitter

        for y in ["tone_event_15", "tone_event_20"]:
            event_col = f"first_{y}"
            post_col = f"post_first_{y}"
            if event_col not in panel.columns:
                continue

            df = panel[panel[post_col] == 0].copy()
            covs = ["mean_curv", "neg_curv_share", "spectral_radius", "alg_connectivity", "eci", "is_em"]
            for c in covs:
                if c in df.columns:
                    df[f"z_{c}"] = zscore_series(df[c]) if c != "is_em" else df[c]

            cox_cols = ["t_month", event_col] + [f"z_{c}" for c in covs if f"z_{c}" in df.columns]
            cox_df = df[cox_cols].dropna().copy()
            if cox_df[event_col].sum() >= 10:
                cph = CoxPHFitter(penalizer=0.01)
                cph.fit(cox_df, duration_col="t_month", event_col=event_col, robust=True)
                out = cph.summary
                name = f"model_cox_first_{y}"
                results[name] = out
                save_csv_and_latex(out, paths.models_dir / f"{name}.csv", paths.models_dir / f"{name}.tex")
                log(f"[Models] Saved {name}")
    except Exception as exc:
        log(f"[Models] Optional Cox model skipped: {exc}")

    return results


# =============================================================================
# 12. SAVE DATA AND MANIFEST
# =============================================================================

def save_core_data(
    cfg: DataConfig,
    paths: OutputPaths,
    statements: pd.DataFrame,
    geom: pd.DataFrame,
    diag: pd.DataFrame,
    panel: pd.DataFrame,
    nets: Dict[pd.Timestamp, nx.DiGraph],
) -> None:
    log("\n--- Save core data outputs ---")

    # Requested figures folder / run data
    statements.to_parquet(paths.data_dir / "01_mpsd_statements_with_sentiment.parquet", index=False)
    geom.to_parquet(paths.data_dir / "02_tone_network_geometry_w48_v6.parquet", index=False)
    diag.to_parquet(paths.data_dir / "04_network_diagnostics_w48_v6.parquet", index=False)
    panel.to_parquet(paths.data_dir / "05_panel_with_tone_events_w48_v6.parquet", index=False)
    with open(paths.data_dir / "03_rolling_tone_networks_w48_v6.pkl", "wb") as f:
        pickle.dump(nets, f)

    # Working copy under sandpile_hgl outputs
    statements.to_parquet(paths.legacy_work_dir / "01_mpsd_statements_with_sentiment.parquet", index=False)
    geom.to_parquet(paths.legacy_work_dir / "02_tone_network_geometry_w48_v6.parquet", index=False)
    diag.to_parquet(paths.legacy_work_dir / "04_network_diagnostics_w48_v6.parquet", index=False)
    panel.to_parquet(paths.legacy_work_dir / "05_panel_with_tone_events_w48_v6.parquet", index=False)
    with open(paths.legacy_work_dir / "03_rolling_tone_networks_w48_v6.pkl", "wb") as f:
        pickle.dump(nets, f)

    log(f"[Data] Saved outputs to: {paths.run_dir}")
    log(f"[Data] Saved working copy to: {paths.legacy_work_dir}")


def write_manifest(
    cfg: DataConfig,
    paths: OutputPaths,
    statements: pd.DataFrame,
    geom: pd.DataFrame,
    diag: pd.DataFrame,
    panel: pd.DataFrame,
) -> None:
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": asdict(cfg),
        "n_statements": int(len(statements)),
        "n_central_banks": int(statements["country_iso3"].nunique()),
        "statement_date_min": str(statements["date"].min()),
        "statement_date_max": str(statements["date"].max()),
        "n_networks": int(len(geom)),
        "network_date_min": str(geom["date"].min()) if not geom.empty else None,
        "network_date_max": str(geom["date"].max()) if not geom.empty else None,
        "avg_edges": float(diag["edges"].mean()) if "edges" in diag.columns else None,
        "avg_density": float(diag["density"].mean()) if "density" in diag.columns else None,
        "avg_largest_component_share": float(diag["largest_component_share"].mean()) if "largest_component_share" in diag.columns else None,
        "panel_shape": list(panel.shape),
        "tone_event_15_count": int(panel["tone_event_15"].sum()) if "tone_event_15" in panel.columns else None,
        "tone_event_20_count": int(panel["tone_event_20"].sum()) if "tone_event_20" in panel.columns else None,
        "output_run_dir": str(paths.run_dir),
        "legacy_work_dir": str(paths.legacy_work_dir),
    }

    with open(paths.logs_dir / "manifest_v6.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    readme = f"""Sandpile Communication-Curvature Pipeline V6
==========================================

Created at: {manifest['created_at']}

Main output folder:
{paths.run_dir}

Subfolders:
- data/    : parquet and pickle replication data
- tables/  : CSV and LaTeX tables
- plots/   : PNG figures
- models/  : model summaries
- logs/    : manifest and run metadata

Core outputs:
- data/01_mpsd_statements_with_sentiment.parquet
- data/02_tone_network_geometry_w48_v6.parquet
- data/03_rolling_tone_networks_w48_v6.pkl
- data/04_network_diagnostics_w48_v6.parquet
- data/05_panel_with_tone_events_w48_v6.parquet

Summary:
- Statements: {manifest['n_statements']}
- Central banks: {manifest['n_central_banks']}
- Networks: {manifest['n_networks']}
- Average edges: {manifest['avg_edges']:.3f}
- Average density: {manifest['avg_density']:.4f}
- Average largest component share: {manifest['avg_largest_component_share']:.4f}
- tone_event_15 count: {manifest['tone_event_15_count']}
- tone_event_20 count: {manifest['tone_event_20_count']}

Note:
The network density is partly determined by edge_quantile={cfg.edge_quantile}.
Do not interpret density as a main substantive result. The substantive network
objects are curvature, negative-curvature share, spectral radius, and component
structure.
"""
    with open(paths.run_dir / "README_V6_outputs.txt", "w", encoding="utf-8") as f:
        f.write(readme)

    log(f"[Manifest] Saved manifest and README to {paths.logs_dir} / {paths.run_dir}")


# =============================================================================
# 13. MAIN PIPELINE
# =============================================================================

def run_pipeline(cfg: Optional[DataConfig] = None) -> Dict[str, Any]:
    cfg = cfg or DataConfig(fred_api_key=os.getenv("FRED_API_KEY"))
    paths = make_output_paths(cfg)

    log("=" * 78)
    log(" Sandpile Communication-Curvature Pipeline (V6) ")
    log("=" * 78)
    log(f"[Output] Tables and figures will be saved under: {paths.run_dir}")

    statements = load_or_create_statements(cfg, paths)
    ext = load_external_data(cfg, paths)
    nets, geom, diag = load_or_build_networks(cfg, paths, statements)
    panel = build_panel(statements, geom, diag, ext, cfg)

    save_core_data(cfg, paths, statements, geom, diag, panel, nets)
    tables = export_tables(statements, geom, diag, panel, paths)
    export_figures(geom, diag, panel, paths)
    models = export_models(panel, paths)
    write_manifest(cfg, paths, statements, geom, diag, panel)

    log("\n" + "=" * 78)
    log(" Pipeline finished.")
    log(f" Outputs: {paths.run_dir}")
    log("=" * 78)

    return {
        "cfg": cfg,
        "paths": paths,
        "statements": statements,
        "ext": ext,
        "nets": nets,
        "geom": geom,
        "diag": diag,
        "panel": panel,
        "tables": tables,
        "models": models,
    }


if __name__ == "__main__":
    run_pipeline()
