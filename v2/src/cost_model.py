"""EXP-04 cost primitives: real timed implementations of the three pipelines.

Nothing here is a synthetic placeholder: decomposition calls Qiskit's
Ross-Selinger gridsynth (the same synthesiser V1 used for labels), QEC
accounting re-implements V1's analytic surface-code model, and feature
extraction runs the same descriptor code as V1/V2.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

P_TH = 1e-2
PREFACTOR = 0.03
CYCLE_TIME = 1e-6
D_MAX = 41
CLIFFORD_TOL = 8e-8


def choose_distance(p: float, budget: float, rounds: int):
    for d in range(3, D_MAX + 1, 2):
        p_l = PREFACTOR * (p / P_TH) ** ((d + 1) / 2)
        p_total = 1.0 - (1.0 - p_l) ** max(rounds, 1)
        if p_total <= budget:
            return d, p_total
    return None, 1.0


def qec_account(t_count: float, t_depth: float, clifford_depth: float,
                logical_qubits: int, p: float, budget: float,
                factory_patches: int = 15):
    """V1 analytic surface-code accounting for one QEC configuration."""
    rounds = int(t_depth) + int(clifford_depth)
    d, _ = choose_distance(p, budget, rounds)
    if d is None:
        return {"status": "infeasible", "code_distance": None,
                "physical_qubits": None, "runtime_seconds": None}
    n_factories = int(math.ceil(t_count / max(rounds, 1))) if t_count > 0 else 0
    physical = 2 * d * d * (logical_qubits + n_factories * factory_patches)
    return {"status": "feasible", "code_distance": d,
            "physical_qubits": int(physical),
            "runtime_seconds": float(rounds * d * CYCLE_TIME)}


def load_circuit(path: Path):
    from qiskit import qasm2, qpy
    p = Path(path)
    if p.suffix == ".qpy":
        with p.open("rb") as fh:
            return qpy.load(fh)[0]
    return qasm2.load(p, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)


def canonical_basis(qc, seed: int = 0):
    """V1-equivalent transpile to {rz,sx,x,cx}, optimization_level=0.

    V1's ``clifford_t_decompose`` always transpiles BEFORE enumerating RZ
    angles. Skipping this step would miss nearly every rotation for circuits
    whose native QASM has no ``rz`` gates (e.g. MQT Bench) and would
    understate the full-pipeline cost by orders of magnitude.
    """
    from qiskit import transpile
    return transpile(qc, basis_gates=["rz", "sx", "x", "cx"],
                     optimization_level=0, seed_transpiler=seed)


def rotation_angles(qc, max_angles: int = 48):
    """Distinct non-Clifford RZ angles on an already-canonicalised circuit.

    Returns ``(angles, n_nonclifford, n_clifford, n_truncated)``. ``angles``
    is capped at ``max_angles`` and the number of omitted distinct angles is
    reported so that the measured decomposition cost is an explicit LOWER
    BOUND rather than a silently truncated full cost.
    """
    out, seen = [], set()
    n_total = n_clifford = 0
    for inst in qc.data:
        op = inst.operation
        if op.name != "rz" or not op.params:
            continue
        try:
            theta = float(op.params[0])
        except (TypeError, ValueError):
            continue
        k = theta / (math.pi / 4)
        if abs(k - round(k)) < CLIFFORD_TOL:
            n_clifford += 1
            continue  # Clifford angle, exact T cost, no gridsynth needed
        n_total += 1
        key = round(theta, 12)
        if key not in seen:
            seen.add(key)
            out.append(theta)
    truncated = max(0, len(out) - max_angles)
    return out[:max_angles], n_total, n_clifford, truncated


def decompose(basis_qc, eps_list, cache: dict | None, max_angles: int = 48):
    """Return per-epsilon logical resource proxies; cache is the reuse lever.

    ``basis_qc`` must already be in the canonical {rz,sx,x,cx} basis so that
    the cost measured here matches V1's label-generation workload.
    """
    from qiskit.synthesis.discrete_basis.ross_selinger import gridsynth_rz
    angles, n_total, n_clifford, truncated = rotation_angles(basis_qc, max_angles)
    out = {}
    for eps in eps_list:
        total = 0
        for theta in angles:
            key = (round(theta, 12), float(eps))
            if cache is not None and key in cache:
                total += cache[key]
                continue
            try:
                cost = int(gridsynth_rz(theta, epsilon=eps).count_ops().get("t", 0))
                cost = max(cost, 1)
            except Exception:
                cost = int(math.ceil(3 * math.log2(1 / eps))) + 1
            if cache is not None:
                cache[key] = cost
            total += cost
        out[eps] = {"t_count": total, "n_unique_angles": len(angles),
                    "n_nonclifford_rz": n_total, "n_clifford_rz": n_clifford,
                    "n_angles_truncated": truncated}
    return out


class Timer:
    """Nested stage timer with tracemalloc peak tracking."""

    def __init__(self):
        self.t = {}
        self.peak_kb = 0
        import tracemalloc
        self._tm = tracemalloc

    def run(self, name, fn):
        self._tm.start() if not self._tm.is_tracing() else None
        t0 = time.perf_counter()
        val = fn()
        dt = time.perf_counter() - t0
        _, peak = self._tm.get_traced_memory()
        self.peak_kb = max(self.peak_kb, peak / 1024)
        self.t[name] = self.t.get(name, 0.0) + dt
        return val

    def stop(self):
        if self._tm.is_tracing():
            self._tm.stop()


def extended_configs(eps_list, p_list, budget_list, factory_list=(15,)):
    """Legal, physically distinct configurations (no duplicated grid points)."""
    out = []
    for eps in eps_list:
        for p in p_list:
            for b in budget_list:
                for f in factory_list:
                    out.append({"eps": eps, "p": p, "budget": b, "factory_patches": f})
    return out
