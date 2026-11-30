"""Serve the built research website with actual, loopback-only model inference."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .data import ROOT

MODELS = ("tabddpm", "ctgan")
MAX_ROWS = 100
MAX_BODY = 4096
LOCAL_FLAG = b"<script>document.documentElement.dataset.localLab='true'</script>"
REQUIRED_ARTIFACTS = (
    "tabddpm.pt", "ctgan.pkl", "generator-preprocessor.joblib",
    "classifier-real-only-0.joblib",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_payload(payload, profiles):
    if not isinstance(payload, dict) or set(payload) != {"model", "rows", "seed", "profile"}:
        raise ValueError("Send exactly model, rows, seed and profile as a JSON object.")
    if payload["model"] not in MODELS or not isinstance(payload["model"], str):
        raise ValueError("model must be tabddpm or ctgan.")
    if type(payload["rows"]) is not int or not 1 <= payload["rows"] <= MAX_ROWS:
        raise ValueError(f"rows must be an integer between 1 and {MAX_ROWS}.")
    if type(payload["seed"]) is not int or not 0 <= payload["seed"] <= 2147483647:
        raise ValueError("seed must be an integer between 0 and 2147483647.")
    if not isinstance(payload["profile"], str) or payload["profile"] not in profiles:
        raise ValueError("Choose a profile listed by /api/health.")
    return payload


class GeneratorService:
    def __init__(self, root=ROOT):
        self.root = Path(root).resolve()
        self.profiles = {}
        self.cache = {}
        self.lock = threading.Lock()
        original = self.root / "results/summaries/research.json"
        self._add_profile("original", "Original study (seed 42)", original,
                          self.root / "artifacts/research")
        extension = self.root / "results/summaries/extension.json"
        if extension.exists():
            metadata = json.loads(extension.read_text(encoding="utf-8"))["metadata"]
            if metadata.get("status") == "completed":
                for source in sorted(metadata["sources"], key=lambda item: item["training_seed"]):
                    seed = source["training_seed"]
                    if type(seed) is not int or not 0 <= seed <= 2147483647:
                        raise ValueError("The completed extension has an invalid training seed.")
                    path = (self.root / source["path"]).resolve()
                    if path != original and not path.is_relative_to(self.root / "results/runs/extension"):
                        raise ValueError("The extension references a source outside its own study.")
                    if path == original:
                        continue  # The original profile already exposes these exact seed-42 weights.
                    artifact = path.parent.parent / "artifacts"
                    if not path.is_file() or not all((artifact / name).is_file() for name in REQUIRED_ARTIFACTS):
                        continue  # A fresh checkout may restore only the original checkpoints.
                    if path.name != "research.json" or digest(path) != source["sha256"]:
                        raise ValueError(f"The extension source for seed {seed} failed verification.")
                    summary = json.loads(path.read_text(encoding="utf-8"))
                    if summary["metadata"].get("seed") != seed:
                        raise ValueError("The extension seed does not match its source.")
                    self._add_profile(f"seed-{seed}", f"Extended study (seed {seed})", path, artifact)

    def _add_profile(self, profile, label, summary_path, artifact):
        if not summary_path.resolve().is_relative_to(self.root):
            raise ValueError("Study summaries must remain inside the project.")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("metadata", {}).get("status") != "completed":
            raise ValueError(f"{label} has no completed experiment summary.")
        artifact = artifact.resolve()
        if not artifact.is_relative_to(self.root):
            raise ValueError("Model artifacts must remain inside the project.")
        manifest_path = summary_path.parent / "artifact-manifest.json"
        if not manifest_path.resolve().is_relative_to(self.root):
            raise ValueError("Artifact manifests must remain inside the project.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        hashes = {}
        for name in REQUIRED_ARTIFACTS:
            path = (artifact / name).resolve()
            if path.parent != artifact:
                raise ValueError("Saved model files must remain inside their study's artifact directory.")
            item = next((item for item in manifest
                         if (self.root / item["path"]).resolve() == path), None)
            if item is None or not path.is_file() or digest(path) != item["sha256"]:
                raise ValueError(f"Missing or unverified artifact for {profile}: {name}. Restore this study's saved artifacts.")
            hashes[name] = item["sha256"]
        self.profiles[profile] = {"label": label, "artifact": artifact, "hashes": hashes}

    def health(self):
        return {"status": "ready", "profiles": [{"id": key, "label": value["label"]}
                for key, value in self.profiles.items()], "models": list(MODELS), "max_rows": MAX_ROWS}

    def _load(self, profile, name):
        key = (profile, name)
        if key not in self.cache:
            import joblib
            import torch
            from ctgan import CTGAN

            from .diffusion import TabDDPM

            torch.set_num_threads(4)
            details = self.profiles[profile]
            path = (details["artifact"] / name).resolve()
            if path.parent != details["artifact"]:
                raise ValueError("Saved model files must remain inside their study's artifact directory.")
            if digest(path) != details["hashes"][name]:
                raise ValueError("An artifact changed after startup; restart after restoring verified files.")
            self.cache[key] = (TabDDPM.load(path) if name == "tabddpm.pt" else
                               CTGAN.load(path) if name == "ctgan.pkl" else joblib.load(path))
        return self.cache[key]

    def generate(self, model, rows, seed, profile):
        validate_payload({"model": model, "rows": rows, "seed": seed, "profile": profile}, self.profiles)
        # The generators change global random-number state; concurrent requests must not overlap.
        with self.lock:
            import joblib
            import numpy as np

            from .run import ctgan_positive

            generator = self._load(profile, "tabddpm.pt" if model == "tabddpm" else "ctgan.pkl")
            preprocessor = self._load(profile, "generator-preprocessor.joblib")
            classifier = self._load(profile, "classifier-real-only-0.joblib")
            started = time.perf_counter()
            if model == "tabddpm":
                nums, cats = generator.sample(rows, label=1, seed=seed)
                records = preprocessor.inverse(nums, cats).assign(y="yes")
            else:
                with joblib.parallel_config(backend="sequential"):
                    records, _ = ctgan_positive(generator, rows, seed)
                for feature, (low, high) in preprocessor.bounds.items():
                    records[feature] = np.rint(records[feature]).clip(low, high).astype(int)
                records.loc[records.pdays.lt(0), "pdays"] = -1
            generation_seconds = time.perf_counter() - started
            started = time.perf_counter()
            values = classifier["encoder"].transform(records[classifier["features"]])
            probabilities = classifier["classifier"].predict_proba(values)[:, 1]
            records["subscription_probability"] = probabilities
            records["predicted_subscription"] = np.where(probabilities >= classifier["threshold"], "yes", "no")
            return {"mode": "live", "model": model, "profile": profile, "seed": seed,
                    "rows": len(records), "columns": list(records.columns),
                    "records": records.to_dict(orient="records"),
                    "generation_seconds": generation_seconds,
                    "prediction_seconds": time.perf_counter() - started, "classifier": "real-only"}


class LabHandler(SimpleHTTPRequestHandler):
    def _json(self, status, value):
        body = json.dumps(value, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_error(self, code, message=None, explain=None):
        self._json(code, {"error": message or self.responses[code][0]})

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def _allowed_request(self):
        port = self.server.server_address[1]
        if self.headers.get("Host", "").lower() not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            self._json(403, {"error": "This server accepts only its loopback address."})
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin.lower() not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
            self._json(403, {"error": "External origins cannot access the local laboratory."})
            return False
        return True

    def do_GET(self):
        if not self._allowed_request():
            return
        path = urlsplit(self.path).path
        if path == "/api/health":
            self._json(200, self.server.service.health())
        elif path == "/api/generate":
            self._json(405, {"error": "Use POST with a JSON generation request."})
        elif path.startswith("/api/"):
            self._json(404, {"error": "Unknown laboratory endpoint."})
        else:
            super().do_GET()

    def do_HEAD(self):
        if self._allowed_request():
            if urlsplit(self.path).path.startswith("/api/"):
                self._json(405, {"error": "Use GET /api/health or POST /api/generate."})
            else:
                super().do_HEAD()

    def do_POST(self):
        if not self._allowed_request():
            return
        if urlsplit(self.path).path != "/api/generate":
            self._json(404, {"error": "Unknown laboratory endpoint."})
            return
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            self._json(415, {"error": "Content-Type must be application/json."})
            return
        try:
            length = int(self.headers.get("Content-Length", "-1"))
            if self.headers.get("Transfer-Encoding") or length < 1:
                raise ValueError("A positive Content-Length is required.")
            if length > MAX_BODY:
                self._json(413, {"error": "Generation request is too large."})
                return
            self.connection.settimeout(10)
            payload = json.loads(self.rfile.read(length))
            profiles = {profile["id"] for profile in self.server.service.health()["profiles"]}
            validate_payload(payload, profiles)
        except (ValueError, UnicodeError) as error:
            self._json(400, {"error": str(error)})
            return
        except TimeoutError:
            self._json(408, {"error": "Timed out while reading the request."})
            return
        try:
            self._json(200, self.server.service.generate(**payload))
        except Exception as error:  # noqa: BLE001 - keep model exceptions inside the HTTP boundary.
            print(f"Local generation failed: {type(error).__name__}: {error}", file=sys.stderr)
            self._json(500, {"error": "Generation failed. Check the local server and its verified artifacts."})

    def do_OPTIONS(self):
        if self._allowed_request():
            self._json(405, {"error": "Only local GET, HEAD and JSON POST requests are supported."})

    do_PUT = do_OPTIONS
    do_PATCH = do_OPTIONS
    do_DELETE = do_OPTIONS
    do_TRACE = do_OPTIONS

    def send_head(self):
        parts = urlsplit(self.path)
        try:
            decoded = unquote(parts.path, errors="strict")
        except UnicodeError:
            self._json(400, {"error": "Invalid URL encoding."})
            return None
        if len(decoded) > 2048:
            self._json(414, {"error": "The requested path is too long."})
            return None
        if parts.scheme or parts.netloc or not decoded.startswith("/") or any(ord(c) < 32 or c in '\\:<>|?*' for c in decoded) or ".." in decoded.split("/"):
            self._json(403, {"error": "Paths must stay inside the built website."})
            return None
        root = Path(self.directory).resolve()
        try:
            target = (root / decoded.lstrip("/")).resolve()
        except (OSError, ValueError):
            self._json(400, {"error": "Invalid website path."})
            return None
        if not target.is_relative_to(root):
            self._json(403, {"error": "Paths must stay inside the built website."})
            return None
        if target.is_dir():
            target /= "index.html"
        if not target.is_file() or not target.resolve().is_relative_to(root):
            self._json(404, {"error": "This file is not part of the built website."})
            return None
        try:
            body = target.read_bytes()
        except OSError:
            self._json(404, {"error": "The requested website file is unavailable."})
            return None
        if target.suffix.lower() == ".html":
            body = body.replace(b"<head>", b"<head>" + LOCAL_FLAG, 1) if b"<head>" in body else LOCAL_FLAG + body
        self.send_response(200)
        self.send_header("Content-Type", self.guess_type(str(target)))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        return io.BytesIO(body)


def create_server(root=ROOT, port=8000, service=None):
    root = Path(root).resolve()
    site = root / "web/out"
    if not (site / "index.html").is_file():
        raise ValueError("Build the website first: npm run build --prefix web (from the repository root).")
    service = service if service is not None else GeneratorService(root)
    server = ThreadingHTTPServer(("127.0.0.1", port), partial(LabHandler, directory=str(site)))
    server.service = service
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        server = create_server(port=args.port)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Cannot start the local laboratory: {error}\n")
    print(f"TermDiff local laboratory: http://127.0.0.1:{args.port}\nActual generation runs on this laptop. Press Ctrl+C to stop.", flush=True)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
