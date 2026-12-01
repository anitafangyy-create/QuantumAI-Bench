"""EXP-00: freeze-check + data audit + artifact inventory (V1 read-only)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import Experiment, ROOT, V2RES, exp_id, load_config
from src.data_audit import run_audit


def main() -> None:
    cfg = load_config("data.yaml")
    ex = Experiment(exp_id("EXP00", "audit"), {"config": cfg, "stage": "EXP-00"},
                    inputs=[ROOT / "processed_data" / "circuit_features.parquet",
                            ROOT / "processed_data" / "logical_resources.parquet",
                            ROOT / "processed_data" / "fault_tolerant_resources.parquet",
                            ROOT / "raw_data" / "circuits_manifest.parquet"])
    ex.log("EXP-00 start: V1 frozen, no V1 file is written")
    out = run_audit()
    for name, df in out["tables"].items():
        ex.table(df, name)
        ex.log(f"  wrote {name}: {len(df)} rows")
    summary = out["summary"]
    summary["missing_qasm_examples"] = out["missing_files"]
    summary["protocol_rerun"] = ("EXP-01 reruns all four V1 protocols with the unified "
                                 "V2 model registry; EXP-00 only validates inputs")
    ex.save_metrics(**summary)
    ex.log("acceptance: " + "PASS" if (
        summary["label_layers"]["logical_rows_check"]
        and summary["label_layers"]["physical_rows_check"]
        and summary["split"]["circuit_grouping_ok"]
        and summary["identity"]["qasm_files_missing_after_rebase"] == 0
    ) else "acceptance: REVIEW (see audit_summary)")
    ex.finalize()
    print("\n=== AUDIT SUMMARY ===")
    import json
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
