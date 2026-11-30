import hashlib
import http.client
import json
import threading

import pytest

from termdiff.lab import REQUIRED_ARTIFACTS, GeneratorService, create_server


class FakeService:
    def __init__(self):
        self.calls = []

    def health(self):
        return {"status": "ready", "profiles": [{"id": "original", "label": "Original study"}],
                "models": ["tabddpm", "ctgan"], "max_rows": 100}

    def generate(self, **payload):
        self.calls.append(payload)
        return {"mode": "live", **payload, "columns": ["y", "subscription_probability", "predicted_subscription"],
                "records": [{"y": "yes", "subscription_probability": .6, "predicted_subscription": "yes"}],
                "generation_seconds": .1, "prediction_seconds": .01, "classifier": "real-only"}


@pytest.fixture
def server(tmp_path):
    site = tmp_path / "web/out"
    site.mkdir(parents=True)
    (site / "index.html").write_text("<!doctype html><html><head></head><body>TermDiff</body></html>")
    (site / "asset.js").write_text("console.log('static');")
    (site / "empty").mkdir()
    (tmp_path / "secret.txt").write_text("outside the website")
    service = FakeService()
    instance = create_server(tmp_path, port=0, service=service)
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    yield instance, service
    instance.shutdown()
    instance.server_close()
    thread.join(timeout=3)


def request(server, method, path, body=None, headers=None):
    connection = http.client.HTTPConnection(*server.server_address, timeout=3)
    connection.request(method, path, body=body, headers=headers or {})
    response = connection.getresponse()
    result = response.status, dict(response.headers), response.read()
    connection.close()
    return result


def test_local_static_flag_health_and_actual_generation_call(server):
    instance, service = server
    assert instance.server_address[0] == "127.0.0.1"
    status, headers, body = request(instance, "GET", "/")
    assert status == 200 and b"dataset.localLab='true'" in body
    assert int(headers["Content-Length"]) == len(body)
    status, _, body = request(instance, "GET", "/api/health")
    assert status == 200 and json.loads(body) == service.health()
    payload = {"model": "ctgan", "rows": 1, "seed": 0, "profile": "original"}
    status, headers, body = request(instance, "POST", "/api/generate", json.dumps(payload),
                                    {"Content-Type": "application/json"})
    assert status == 200 and service.calls == [payload]
    result = json.loads(body)
    assert result["mode"] == "live" and result["classifier"] == "real-only"
    assert result["records"][0]["predicted_subscription"] == "yes"
    assert "Access-Control-Allow-Origin" not in headers


@pytest.mark.parametrize("changes", [
    {"rows": True}, {"rows": 0}, {"rows": 101}, {"rows": 2.0},
    {"seed": False}, {"seed": -1}, {"seed": 2147483648}, {"seed": "42"},
    {"profile": "../../artifacts"}, {"profile": []}, {"model": "other"},
    {"checkpoint": "anything.pkl"},
])
def test_invalid_generation_never_reaches_model(server, changes):
    instance, service = server
    payload = {"model": "tabddpm", "rows": 2, "seed": 42, "profile": "original", **changes}
    status, _, body = request(instance, "POST", "/api/generate", json.dumps(payload),
                              {"Content-Type": "application/json"})
    assert status == 400 and "error" in json.loads(body)
    assert not service.calls


@pytest.mark.parametrize("method,path,status", [
    ("GET", "/empty/", 404), ("GET", "/missing", 404),
    ("GET", "/../secret.txt", 403), ("GET", "/%2e%2e/secret.txt", 403),
    ("GET", "/C%3A/secret.txt", 403), ("GET", "/api/unknown", 404),
    ("GET", "/%01invalid", 403), ("GET", "/%7Cinvalid", 403),
    ("GET", "/api/generate", 405), ("OPTIONS", "/api/generate", 405),
])
def test_no_directory_listing_outside_files_or_unknown_api(server, method, path, status):
    instance, _ = server
    actual, _, body = request(instance, method, path)
    assert actual == status and "error" in json.loads(body)
    assert b"outside the website" not in body
    status, _, body = request(instance, "GET", "/asset.js")
    assert status == 200 and body == b"console.log('static');"


def test_external_origin_host_bad_json_and_large_requests_are_rejected(server):
    instance, service = server
    payload = json.dumps({"model": "ctgan", "rows": 1, "seed": 42, "profile": "original"})
    for headers in ({"Origin": "https://example.org"}, {"Host": "example.org"}, {"Origin": "null"}):
        status, result_headers, _ = request(instance, "POST", "/api/generate", payload,
                                             {"Content-Type": "application/json", **headers})
        assert status == 403 and "Access-Control-Allow-Origin" not in result_headers
    assert request(instance, "POST", "/api/generate", payload)[0] == 415
    assert request(instance, "POST", "/api/generate", "{", {"Content-Type": "application/json"})[0] == 400
    assert request(instance, "POST", "/api/generate", "x" * 4097, {"Content-Type": "application/json"})[0] == 413
    assert not service.calls


def test_model_failure_is_a_json_error_without_its_traceback(server):
    instance, service = server

    def fail(**payload):
        raise RuntimeError("internal model diagnostic")

    service.generate = fail
    payload = json.dumps({"model": "ctgan", "rows": 1, "seed": 42, "profile": "original"})
    status, _, body = request(instance, "POST", "/api/generate", payload,
                              {"Content-Type": "application/json"})
    assert status == 500 and "Generation failed" in json.loads(body)["error"]
    assert b"internal model diagnostic" not in body and b"Traceback" not in body


def add_study(root, summary, artifact, seed=42):
    summary.parent.mkdir(parents=True, exist_ok=True)
    artifact.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps({"metadata": {"status": "completed", "seed": seed}}))
    manifest = []
    for name in REQUIRED_ARTIFACTS:
        path = artifact / name
        path.write_bytes(b"test-only artifact bytes")
        manifest.append({"path": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (summary.parent / "artifact-manifest.json").write_text(json.dumps(manifest))


def test_only_hash_verified_completed_profiles_are_available(tmp_path):
    original = tmp_path / "results/summaries/research.json"
    add_study(tmp_path, original, tmp_path / "artifacts/research")
    partial = tmp_path / "results/runs/extension/base-seed44/results/research.json"
    add_study(tmp_path, partial, partial.parent.parent / "artifacts", 44)
    extended = tmp_path / "results/runs/extension/base-seed43/results/research.json"
    add_study(tmp_path, extended, extended.parent.parent / "artifacts", 43)
    extension_path = tmp_path / "results/summaries/extension.json"
    extension_path.write_text(json.dumps({"metadata": {"status": "running"}}))
    assert [p["id"] for p in GeneratorService(tmp_path).health()["profiles"]] == ["original"]
    extension_path.write_text(json.dumps({"metadata": {"status": "completed", "sources": [
        {"training_seed": 45, "path": "results/runs/extension/base-seed45/results/research.json", "sha256": "not-present"},
    ]}}))
    assert [p["id"] for p in GeneratorService(tmp_path).health()["profiles"]] == ["original"]
    extension_path.write_text(json.dumps({"metadata": {"status": "completed", "sources": [
        {"training_seed": 43, "path": extended.relative_to(tmp_path).as_posix(),
         "sha256": hashlib.sha256(extended.read_bytes()).hexdigest()},
    ]}}))
    assert [p["id"] for p in GeneratorService(tmp_path).health()["profiles"]] == ["original", "seed-43"]
    (extended.parent.parent / "artifacts/ctgan.pkl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="unverified artifact"):
        GeneratorService(tmp_path)


def test_startup_explains_missing_static_build(tmp_path):
    with pytest.raises(ValueError, match="npm run build"):
        create_server(tmp_path, port=0, service=FakeService())
