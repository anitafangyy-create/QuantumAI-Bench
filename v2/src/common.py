"""V2.0 shared infrastructure.

Design rules (from the TQC V2.0 technical specification):
  * V1.0 files are frozen and never modified; all new work lives under v2/.
  * Every experiment gets a unique ID and a self-contained run directory with
    config.yaml, command.txt, environment.txt, input_manifest.json,
    metrics.json, logs.txt and SHA256SUMS.
  * Any number in the paper must trace back to an experiment ID.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

# v2/src/common.py -> parents[0]=src, [1]=v2, [2]=project root
ROOT = Path(os.environ.get("QAIB_ROOT", Path(__file__).resolve().parents[2])).resolve()
V2 = ROOT / "v2"
PROC = ROOT / "processed_data"
RAW = ROOT / "raw_data"
EVAL = ROOT / "results" / "evaluation"
FIG = ROOT / "results" / "figures"
V2RES = V2 / "results"
CIRCUITS = RAW / "circuits"

# Absolute paths stored in V1's manifest were produced on macOS. Rebase by
# filename only, never by guessing a new directory layout.
LEGACY_PREFIX = "/Users/fangyuanyuan/Downloads/机构项目/量子计算机/QuantumAI-Bench"


def rebase(path: str | Path | None) -> Path | None:
    """Map a V1 qasm_path (macOS absolute) onto this machine's circuits dir."""
    if path is None or (isinstance(path, float) and pd.isna(path)):
        return None
    s = str(path)
    if not s or s == "nan":
        return None
    p = Path(s)
    if p.is_absolute():
        candidate = CIRCUITS / p.name
        if candidate.exists():
            return candidate
        # fall back to relative-to-root interpretation
        try:
            rel = p.relative_to(LEGACY_PREFIX)
            candidate = ROOT / rel
            if candidate.exists():
                return candidate
        except ValueError:
            pass
        return CIRCUITS / p.name
    return ROOT / p


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: str | Path, expected: str) -> bool:
    """Raise ``RuntimeError`` if the on-disk hash does not match ``expected``."""
    p = Path(path)
    if not p.exists():
        raise RuntimeError(f"input missing: {p}")
    actual = sha256_file(p)
    if actual != expected:
        raise RuntimeError(f"SHA256 mismatch: {p}\n  expected {expected}\n  got {actual}")
    return True


def feature_tier_columns(tier: str, with_config: bool = True) -> list[str]:
    """Unified structural feature tiers.

    ``raw22`` = 22 pre-decomposition structural descriptors; ``full28`` = all
    28 structural descriptors. The three FTRE configuration variables
    (``log_epsilon``, ``log_p``, ``log_budget``) are appended separately; the
    model input is therefore 22+3 or 28+3, never a bare 22/28 dimension.
    """
    if tier == "raw22":
        base = RAW_FEATURES
    elif tier == "full28":
        base = STRUCT_FEATURES
    else:
        raise ValueError(f"unknown feature tier: {tier}")
    return list(base) + (CONFIG_FEATURES if with_config else [])


def get_feature_columns(tier: str, df: pd.DataFrame,
                        with_config: bool = True) -> list[str]:
    """Tier columns present in ``df`` (same rule in every experiment)."""
    return [c for c in feature_tier_columns(tier, with_config) if c in df.columns]


def load_config(name: str) -> dict:
    p = V2 / "configs" / name
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def load_v1():
    """Load the three frozen V1 tables plus the circuit manifest."""
    feat = pd.read_parquet(PROC / "circuit_features.parquet")
    lab = pd.read_parquet(PROC / "logical_resources.parquet")
    ft = pd.read_parquet(PROC / "fault_tolerant_resources.parquet")
    man = pd.read_parquet(RAW / "circuits_manifest.parquet")
    return feat, lab, ft, man


def v1_inputs() -> list[Path]:
    """The four processed/raw tables every V1-derived experiment consumes."""
    return [PROC / "circuit_features.parquet",
            PROC / "logical_resources.parquet",
            PROC / "fault_tolerant_resources.parquet",
            RAW / "circuits_manifest.parquet"]


def merge_v1(feat: pd.DataFrame, lab: pd.DataFrame, ft: pd.DataFrame) -> pd.DataFrame:
    """Reproduce V1 train_models.load_data() exactly (same joins, same filters)."""
    keep = ["circuit_id"] + [c for c in STRUCT_FEATURES if c in feat.columns]
    df = ft.merge(
        lab[["circuit_id", "synthesis_epsilon", "logical_t_count",
             "logical_t_depth", "logical_qubits"]],
        on=["circuit_id", "synthesis_epsilon"], how="inner")
    df = df.merge(feat[keep].drop_duplicates("circuit_id"), on="circuit_id",
                  how="left", suffixes=("", "_feat"))
    import numpy as np
    df["log_epsilon"] = np.log10(df["synthesis_epsilon"])
    df["log_p"] = np.log10(df["physical_error_rate"])
    df["log_budget"] = np.log10(df["logical_error_budget"])
    df = df[df["status"] == "feasible"].copy()
    for t in ("logical_t_count", "logical_t_depth", "logical_qubits",
              "physical_qubits", "runtime_seconds"):
        df[t] = pd.to_numeric(df[t], errors="coerce")
    return df.dropna(subset=["logical_t_count", "logical_t_depth",
                             "logical_qubits", "physical_qubits", "runtime_seconds"])


STRUCT_FEATURES = [
    "num_qubits", "gate_count", "circuit_depth", "one_qubit_gates", "two_qubit_gates",
    "multi_qubit_gates", "cx_count", "t_count_orig", "tdg_count_orig", "ccx_count_orig",
    "rz_count_orig", "distinct_gate_types", "gate_type_entropy", "gate_density",
    "gates_per_layer", "depth_per_qubit", "interaction_edges", "degree_mean", "degree_max",
    "graph_density", "connected_components", "largest_component",
    "n_clifford_rz", "n_nonclifford_rz", "t_count_clifford_part", "t_depth_structural",
    "clifford_ops_after_ct", "cx_after_ct",
]
# The first 22 are computable from the raw (pre-decomposition) circuit; the last
# six require the Clifford+T decomposition and are the expensive tier.
RAW_FEATURES = STRUCT_FEATURES[:22]
POST_DECOMP_FEATURES = STRUCT_FEATURES[22:]
CONFIG_FEATURES = ["log_epsilon", "log_p", "log_budget"]
EXTERNAL_SOURCE = "qcircuitbench"
TARGETS = ["logical_t_count", "logical_t_depth", "logical_qubits",
           "physical_qubits", "runtime_seconds"]


class Experiment:
    """Self-contained run directory for one experiment."""

    def __init__(self, exp_id: str, config: dict, inputs: list[Path] | None = None):
        self.exp_id = exp_id
        self.dir = V2RES / exp_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        (self.dir / "config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
        (self.dir / "command.txt").write_text(" ".join(sys.argv) + "\n")
        (self.dir / "environment.txt").write_text(self._environment())
        im = {}
        self.input_missing: list[str] = []
        for p in inputs or []:
            p = Path(p)
            key = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
            if p.exists():
                im[key] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            else:
                im[key] = {"exists": False}
                self.input_missing.append(key)
        (self.dir / "input_manifest.json").write_text(json.dumps(im, indent=2) + "\n")
        self.metrics: dict = {}

    @staticmethod
    def _environment() -> str:
        import importlib.metadata as md
        lines = [
            f"utc: {datetime.now(timezone.utc).isoformat()}",
            f"host: {platform.node()}",
            f"platform: {platform.platform()}",
            f"python: {sys.version.split()[0]}",
            f"cpu_count: {os.cpu_count()}",
        ]
        for m in ("numpy", "pandas", "scipy", "scikit-learn", "qiskit",
                  "xgboost", "torch", "matplotlib", "pyarrow"):
            try:
                lines.append(f"{m}: {md.version(m)}")
            except Exception:
                lines.append(f"{m}: missing")
        try:
            import torch
            lines.append(f"cuda_available: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                lines.append(f"gpu: {torch.cuda.get_device_name(0)}")
        except Exception:
            pass
        try:
            out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version",
                                           "--format=csv,noheader"], text=True, timeout=10)
            lines.append("nvidia_smi: " + out.strip().replace("\n", " | "))
        except Exception:
            pass
        return "\n".join(lines) + "\n"

    def log(self, msg: str) -> None:
        line = f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with (self.dir / "logs.txt").open("a") as fh:
            fh.write(line + "\n")

    def require_inputs(self) -> None:
        """Raise if any registered input is missing; fail before producing results."""
        if self.input_missing:
            raise RuntimeError("missing experiment inputs: " + ", ".join(self.input_missing))

    def save_metrics(self, **kwargs) -> None:
        self.metrics.update(kwargs)
        (self.dir / "metrics.json").write_text(json.dumps(self.metrics, indent=2,
                                                          ensure_ascii=False, default=str) + "\n")

    def table(self, df: pd.DataFrame, name: str) -> Path:
        p = self.dir / name
        df.to_csv(p, index=False)
        return p

    def finalize(self) -> Path:
        sums = []
        for p in sorted(self.dir.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS":
                sums.append(f"{sha256_file(p)}  {p.relative_to(self.dir)}")
        (self.dir / "SHA256SUMS").write_text("\n".join(sums) + "\n")
        return self.dir / "SHA256SUMS"


def exp_id(stage: str, tag: str = "") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"{stage}_{tag + '_' if tag else ''}v2_{stamp}"
