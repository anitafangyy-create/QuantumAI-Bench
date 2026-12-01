#!/usr/bin/env python
"""QASMBench third-source transpile probe.

Parses each OpenQASM 2.0 file with qiskit.qasm2 and transpiles it to the
paper's target basis {rz, sx, x, cx}. Records per-file success/failure,
qubit count, transpiled depth and op counts. Used to decide whether QASMBench
can serve as the third cross-source corpus (EXP15).

Usage:
  python v2/scripts/qasmb_transpile_probe.py --qasm-dir raw_data/QASMBench/probe_20261125 \
      --out raw_data/QASMBench/probe_20261125/transpile_probe.json [--timeout 60]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import signal
import time

BASIS = ["rz", "sx", "x", "cx"]

# QASMBench files assume an extended qelib (rzz/cswap/cry/swap/sx are not in
# Qiskit's bundled qelib1.inc). Define them in terms of qelib primitives so the
# parser accepts the files; this is a dialect shim, not a circuit change.
PREAMBLE = """
gate sx q { u3(pi/2,-pi/2,pi/2) q; }
gate swap a,b { cx a,b; cx b,a; cx a,b; }
gate cswap a,b,c { cx c,b; ccx a,b,c; cx c,b; }
gate cry(theta) a,b { ry(theta/2) b; cx a,b; ry(-theta/2) b; cx a,b; }
gate rzz(theta) a,b { cx a,b; rz(theta) b; cx a,b; }
"""


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def family_of(path: str) -> str:
    name = os.path.basename(path).replace(".qasm", "")
    parts = name.split("__")
    stem = parts[-1]
    stem = re.split(r"_n?\d", stem)[0]
    return stem or name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qasm-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--preamble", action="store_true",
                    help="insert extended-qelib gate definitions (sx/swap/cswap/cry/rzz)")
    args = ap.parse_args()

    from qiskit import qasm2, transpile

    files = sorted(glob.glob(os.path.join(args.qasm_dir, "**", "*.qasm"), recursive=True))
    rows = []
    ok = 0
    fail = 0
    t_start = time.time()

    for f in files:
        rec = {
            "path": os.path.relpath(f, args.qasm_dir),
            "family": family_of(f),
            "status": None,
            "qubits": None,
            "depth": None,
            "ops": None,
            "error": None,
            "seconds": None,
        }
        t0 = time.time()
        old = signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(args.timeout)
        try:
            text = open(f, encoding="utf-8", errors="ignore").read()
            if args.preamble:
                inc = 'include "qelib1.inc";'
                if inc in text:
                    text = text.replace(inc, inc + "\n" + PREAMBLE, 1)
                else:
                    text = PREAMBLE + "\n" + text
            qc = qasm2.loads(text)
            rec["qubits"] = qc.num_qubits
            out = transpile(qc, basis_gates=BASIS, optimization_level=1)
            rec["depth"] = out.depth()
            ops = {k: int(v) for k, v in out.count_ops().items()}
            rec["ops"] = ops
            nonbasis = {k: v for k, v in ops.items() if k not in BASIS + ["measure", "barrier", "reset"]}
            rec["status"] = "ok" if not nonbasis else "ok_nonbasis"
            rec["nonbasis_ops"] = nonbasis
            ok += 1
        except _Timeout:
            rec["status"] = "timeout"
            rec["error"] = f"timeout>{args.timeout}s"
            fail += 1
        except Exception as exc:  # noqa: BLE001 - record every failure mode
            rec["status"] = "fail"
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            fail += 1
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
            rec["seconds"] = round(time.time() - t0, 2)
        rows.append(rec)
        print(f"{rec['status']:>12} {rec['path']} q={rec['qubits']} {rec['seconds']}s", flush=True)

    ok_rows = [r for r in rows if r["status"] in ("ok", "ok_nonbasis")]
    le60 = [r for r in ok_rows if (r["qubits"] or 0) <= 60]
    fams = sorted({r["family"] for r in le60})
    summary = {
        "n_files": len(rows),
        "n_ok": ok,
        "n_fail": fail,
        "n_ok_le60_qubits": len(le60),
        "n_families_le60": len(fams),
        "families_le60": fams,
        "basis": BASIS,
        "timeout_seconds": args.timeout,
        "elapsed_seconds": round(time.time() - t_start, 1),
        "qiskit_version": __import__("qiskit").__version__,
        "rows": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
