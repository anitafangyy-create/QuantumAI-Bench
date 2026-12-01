"""EXP-02 gate-basis canonicalisation.

This is a *compiler representation* experiment, not string substitution.
Every circuit is parsed into a Qiskit QuantumCircuit and transpiled to the
common basis B = {rz, sx, x, cx} at optimization_level=0 so that no gate
count is artificially reduced by optimisation. The 22 raw descriptors are
then recomputed from the canonical circuit with the same definitions as
V1's build_dataset.circuit_features().

Semantic equivalence is checked (where computationally feasible) with a
statevector comparison up to global phase. Circuits that cannot be validated
are reported as such; they are never silently dropped.
"""
from __future__ import annotations

import hashlib
import math
import signal
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

BASIS = ["rz", "sx", "x", "cx"]
EXCLUDE_OPS = {"measure", "barrier", "reset"}
SEMANTIC_MAX_QUBITS = 10


class _Timeout(Exception):
    pass


def _alarm(_signum, _frame):
    raise _Timeout("transpile/validate exceeded per-circuit budget")


def load_circuit(path: Path):
    from qiskit import qasm2, qpy
    p = Path(path)
    if p.suffix == ".qpy":
        with p.open("rb") as fh:
            qcs = qpy.load(fh)
        return qcs[0]
    return qasm2.load(p, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)


def strip_nonunitary(qc):
    from qiskit import QuantumCircuit
    out = QuantumCircuit(qc.num_qubits, qc.num_clbits)
    for inst in qc.data:
        if inst.operation.name in EXCLUDE_OPS:
            continue
        qargs = [out.qubits[qc.find_bit(q).index] for q in inst.qubits]
        cargs = [out.clbits[qc.find_bit(c).index] for c in inst.clbits]
        out.append(inst.operation, qargs, cargs)
    return out


def gate_statistics(qc):
    one_q = two_q = multi_q = 0
    counts: Counter = Counter()
    for inst in qc.data:
        name = inst.operation.name
        if name in EXCLUDE_OPS:
            continue
        arity = len(inst.qubits)
        if arity == 1:
            one_q += 1
        elif arity == 2:
            two_q += 1
        else:
            multi_q += 1
        counts[name] += 1
    return {"one": one_q, "two": two_q, "multi": multi_q,
            "total": one_q + two_q + multi_q, "counts": counts}


def interaction_graph_stats(qc):
    n = qc.num_qubits
    edges: dict[tuple[int, int], int] = {}
    for inst in qc.data:
        if inst.operation.name in EXCLUDE_OPS or len(inst.qubits) != 2:
            continue
        a, b = (qc.find_bit(q).index for q in inst.qubits)
        key = (min(a, b), max(a, b))
        edges[key] = edges.get(key, 0) + 1
    degree = [0] * n
    for (a, b) in edges:
        degree[a] += 1
        degree[b] += 1
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b) in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    comps = Counter(find(i) for i in range(n))
    density = len(edges) / (n * (n - 1) / 2) if n > 1 else 0.0
    return {
        "interaction_edges": len(edges),
        "degree_mean": float(np.mean(degree)) if degree else 0.0,
        "degree_max": int(np.max(degree)) if degree else 0,
        "graph_density": float(density),
        "connected_components": len(comps),
        "largest_component": max(comps.values(), default=0),
        "weighted_edge_sum": int(sum(edges.values())),
    }


def circuit_features(qc) -> dict:
    """V1-compatible 22 raw descriptors, recomputed after canonicalisation."""
    core = strip_nonunitary(qc)
    st = gate_statistics(core)
    c = st["counts"]
    depth = core.depth()
    n = core.num_qubits
    probs = np.array(list(c.values()), dtype=float) if c else np.array([0.0])
    probs = probs / probs.sum() if probs.sum() else probs
    entropy = float(-(probs * np.log2(probs + 1e-12)).sum()) if c else 0.0
    f = {
        "num_qubits": n, "num_clbits": qc.num_clbits,
        "gate_count": st["total"], "circuit_depth": depth,
        "one_qubit_gates": st["one"], "two_qubit_gates": st["two"],
        "multi_qubit_gates": st["multi"],
        "cx_count": int(c.get("cx", 0)), "t_count_orig": int(c.get("t", 0)),
        "tdg_count_orig": int(c.get("tdg", 0)), "ccx_count_orig": int(c.get("ccx", 0)),
        "rz_count_orig": int(c.get("rz", 0)),
        "measure_count": int(c.get("measure", 0)),
        "distinct_gate_types": len(c), "gate_type_entropy": entropy,
        "gate_density": st["total"] / max(1, n * depth),
        "gates_per_layer": st["total"] / max(1, depth),
        "depth_per_qubit": depth / max(1, n),
    }
    f.update(interaction_graph_stats(core))
    return f


def canonical_hash(qc) -> str:
    """Semantic hash of the canonical gate sequence (not a file-text hash).

    Bit indices must be resolved against the *stripped* circuit that owns
    the instruction qubits, otherwise Qiskit raises 'Could not locate bit'.
    """
    core = strip_nonunitary(qc)
    h = hashlib.sha256()
    h.update(f"n={core.num_qubits};".encode())
    for inst in core.data:
        op = inst.operation
        params = []
        for p in getattr(op, "params", []):
            try:
                params.append(f"{float(p):.12f}")
            except (TypeError, ValueError):
                params.append(str(p))
        qubits = ",".join(str(core.find_bit(q).index) for q in inst.qubits)
        h.update(f"|{op.name}({';'.join(params)})[{qubits}]".encode())
    return h.hexdigest()


def semantic_validate(orig, canon, max_qubits: int = SEMANTIC_MAX_QUBITS) -> dict:
    """Statevector equivalence up to global phase on small circuits."""
    from qiskit.quantum_info import Statevector
    out = {"validation_method": "statevector_equiv", "validation_success": None,
           "global_phase_difference": None, "statevector_fidelity": None, "notes": ""}
    core_o, core_c = strip_nonunitary(orig), strip_nonunitary(canon)
    if core_o.num_qubits > max_qubits:
        out.update({"validation_method": "skipped_qubits",
                    "validation_success": None,
                    "notes": f"n={core_o.num_qubits} > {max_qubits}; statevector intractable"})
        return out
    try:
        a, b = Statevector.from_instruction(core_o), Statevector.from_instruction(core_c)
        fid = float(abs(np.vdot(a.data, b.data)) ** 2)
        equiv = bool(a.equiv(b))
        phase = float((core_c.global_phase - core_o.global_phase) % (2 * math.pi))
        out.update({"validation_success": equiv, "statevector_fidelity": round(fid, 12),
                    "global_phase_difference": round(phase, 12),
                    "notes": "equiv = equality up to global phase"})
    except Exception as exc:
        out.update({"validation_method": "statevector_failed",
                    "validation_success": False,
                    "notes": f"{type(exc).__name__}: {str(exc)[:160]}"})
    return out


def process_one(task: tuple, timeout_seconds: int = 30) -> dict:
    """Worker: parse -> transpile -> validate -> hash -> recompute descriptors."""
    circuit_id, path, source = task
    rec = {"circuit_id": circuit_id, "source_dataset": source,
           "original_gate_count": None, "canonical_gate_count": None,
           "unsupported_gate_count": 0, "transpile_success": False,
           "transpile_runtime": None, "canonical_hash": None,
           "qasm_format": Path(path).suffix.lstrip("."), "error": ""}
    feats, sem = {}, {"validation_method": "not_run", "validation_success": None,
                      "global_phase_difference": None, "statevector_fidelity": None,
                      "notes": ""}
    old_handler = None
    try:
        old_handler = signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
        t0 = time.perf_counter()
        qc = load_circuit(Path(path))
        st = gate_statistics(strip_nonunitary(qc))
        rec["original_gate_count"] = st["total"]
        from qiskit import transpile
        # Count gates outside the target basis before translation; this is the
        # representation mismatch the experiment is designed to remove.
        unsupported = {k: v for k, v in st["counts"].items() if k not in BASIS}
        rec["unsupported_gate_count"] = int(sum(unsupported.values()))
        canon = transpile(qc, basis_gates=BASIS, optimization_level=0)
        rec["transpile_runtime"] = round(time.perf_counter() - t0, 6)
        rec["transpile_success"] = True
        rec["canonical_gate_count"] = gate_statistics(strip_nonunitary(canon))["total"]
        rec["canonical_hash"] = canonical_hash(canon)
        sem = semantic_validate(qc, canon)
        feats = circuit_features(canon)
    except _Timeout:
        rec["error"] = f"timeout_after_{timeout_seconds}s"
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    finally:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)
        except Exception:
            pass
    sem["circuit_id"] = circuit_id
    return {"log": rec, "features": feats, "semantic": sem}


def drift_diagnostics(df: pd.DataFrame, feats: list[str], label_col: str = "source"):
    """KS / Wasserstein / PSI / standardised mean difference, MQT vs QCB."""
    from scipy.stats import ks_2samp, wasserstein_distance
    a = df[df[label_col] != "qcircuitbench"]
    b = df[df[label_col] == "qcircuitbench"]
    rows = []
    for f in feats:
        x = pd.to_numeric(a[f], errors="coerce").dropna().to_numpy(dtype=float)
        y = pd.to_numeric(b[f], errors="coerce").dropna().to_numpy(dtype=float)
        if len(x) < 5 or len(y) < 5:
            continue
        ks = ks_2samp(x, y)
        wd = wasserstein_distance(x, y)
        pooled = np.concatenate([x, y])
        edges = np.unique(np.quantile(pooled, np.linspace(0, 1, 11)))
        if len(edges) < 3:
            edges = np.array([pooled.min(), np.median(pooled), pooled.max()])
        px = np.histogram(x, bins=edges)[0] / len(x) + 1e-6
        py = np.histogram(y, bins=edges)[0] / len(y) + 1e-6
        psi = float(np.sum((px - py) * np.log(px / py)))
        sd = np.sqrt((x.var() + y.var()) / 2) or 1.0
        smd = float((x.mean() - y.mean()) / sd)
        rows.append({"feature": f, "mqt_median": float(np.median(x)),
                     "qcb_median": float(np.median(y)), "ks_stat": float(ks.statistic),
                     "ks_pvalue": float(ks.pvalue), "wasserstein": float(wd),
                     "psi": psi, "standardised_mean_difference": smd})
    return pd.DataFrame(rows).sort_values("ks_stat", ascending=False).reset_index(drop=True)
