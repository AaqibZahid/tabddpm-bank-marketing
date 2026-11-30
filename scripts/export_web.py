"""Publish only completed authentic result summaries into the static website."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "results/summaries"
target = ROOT / "web/public/data"
summary = json.loads((source / "research.json").read_text(encoding="utf-8"))
if summary["metadata"]["status"] != "completed":
    raise ValueError("Only a completed full experiment may be exported")
if summary["metadata"].get("ctgan_transform_backend") != "sequential":
    raise ValueError("Only the deterministic sequential CTGAN study may be published")
if any("semantic_contact_violation_rate" not in generator["fidelity"] for generator in summary["generators"].values()):
    raise ValueError("Finalize the decoded-row semantic diagnostics before publishing")
if summary["dataset"]["rows"] != 45211 or summary["dataset"]["removed"] != ["duration"]:
    raise ValueError("Unexpected research dataset or leakage policy")
conditions = {(row["method"], row["ratio"]) for row in summary["experiments"]}
expected = {("Real only", 0)} | {(method, ratio) for method in
    ("Random oversampling", "CTGAN", "TabDDPM") for ratio in (0.5, 1.0)}
if conditions != expected:
    raise ValueError("Incomplete baseline/ratio experiment matrix")
for row in summary["experiments"]:
    if any(not 0 <= row[key] <= 1 for key in ("precision", "recall", "f1", "pr_auc")):
        raise ValueError("Invalid metric")
target.mkdir(parents=True, exist_ok=True)
files = ["research.json", "tabddpm-examples.csv", "ctgan-examples.csv", "metrics.csv", "artifact-manifest.json"]
if (source / "extension.json").exists():
    extension = json.loads((source / "extension.json").read_text(encoding="utf-8"))
    selection = json.loads((source / "extension-selection.json").read_text(encoding="utf-8"))
    protocol_path = source / "extension-protocol.json"
    if (extension["metadata"]["status"] != "completed"
            or extension["metadata"]["training_seeds"] != [42, 43, 44]
            or extension["metadata"]["selection"] != selection
            or selection["selection_uses_test"]
            or selection["protocol_sha256"] != hashlib.sha256(protocol_path.read_bytes()).hexdigest()
            or len(extension["experiments"]) != 43
            or {(r["method"], r["ratio"]) for r in extension["conditions"]} != expected):
        raise ValueError("Incomplete or inconsistent exploratory extension")
    pilot_path = source / "extension-pilot-validation.json"
    if (json.loads(pilot_path.read_text(encoding="utf-8"))["metadata"]["status"] != "validation-only"
            or hashlib.sha256(pilot_path.read_bytes()).hexdigest() != selection["pilot_summary_sha256"]):
        raise ValueError("Pilot validation evidence does not match frozen selection")
    files += ["extension.json", "extension-protocol.json", "extension-selection.json", "extension-pilot-validation.json"]
for name, study in (("improvements.json", "exploratory-quality-and-baseline-checks"),
                    ("split-study.json", "exploratory-generator-split-sensitivity"),
                    ("generator-tuning.json", "exploratory-per-generator-budget-selection")):
    path = source / name
    if not path.exists():
        continue
    follow_up = json.loads(path.read_text(encoding="utf-8"))
    if follow_up["metadata"]["status"] != "completed" or follow_up["metadata"]["study"] != study:
        raise ValueError(f"Only completed authentic follow-up evidence may be exported: {name}")
    if name == "improvements.json":
        if len(follow_up["baselines"]["experiments"]) != 12 or len(follow_up["constraints"]["experiments"]) != 8:
            raise ValueError("Incomplete weighting/calibration/constraint comparison")
        protocol = json.dumps(follow_up["metadata"]["protocol"], indent=2).encode("utf-8")
        if hashlib.sha256(protocol).hexdigest() != follow_up["metadata"]["protocol_sha256"]:
            raise ValueError("Follow-up protocol hash mismatch")
    if name == "split-study.json":
        frozen = source / "split-protocol.json"
        if (len(follow_up["experiments"]) != 57 or len(follow_up["conditions"]) != 7
                or hashlib.sha256(frozen.read_bytes()).hexdigest() != follow_up["metadata"]["protocol_sha256"]):
            raise ValueError("Incomplete or inconsistent split-sensitivity evidence")
        files.append("split-protocol.json")
    files.append(name)
manifest = []
for name in files:
    # Git/hosting normalize text to LF; hash the exact bytes visitors receive.
    content = (source / name).read_bytes()
    # Extension provenance references exact frozen-source hashes.
    frozen = name.startswith("extension") or name in {"improvements.json", "split-study.json", "split-protocol.json", "generator-tuning.json"}
    (target / name).write_bytes(content if frozen else content.replace(b"\r\n", b"\n"))
    content = (target / name).read_bytes()
    manifest.append({"file": name, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
(target / "snapshot-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")
print(f"Exported {len(files)} verified result files to {target}")
