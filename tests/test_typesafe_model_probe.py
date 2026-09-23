"""Hosted model discovery must validate identity and propagate HTTP failures."""

import hashlib

import httpx
import pytest

from benchmarks.local_memory import heldout_run


@pytest.mark.parametrize("observed", ["jev-1.13.0", None, ""])
def test_probe_requires_reported_identity(monkeypatch, observed):
    def post(url, *, json, headers, timeout):
        assert url == "https://api.typesafe.ai/v1/systemone"
        assert json["model"] == "jev-latest"
        assert headers["Authorization"] == "Bearer test-credential"
        assert timeout == 30.0
        return httpx.Response(200, json={"model": observed}, request=httpx.Request("POST", url))

    monkeypatch.setattr(heldout_run.httpx, "post", post)
    if not observed:
        with pytest.raises(RuntimeError, match="did not report a model identity"):
            heldout_run._live_typesafe_model(
                "https://api.typesafe.ai/v1/", "test-credential", "jev-latest"
            )
        return
    metadata = heldout_run._live_typesafe_model(
        "https://api.typesafe.ai/v1/", "test-credential", "jev-latest"
    )
    assert metadata["name"] == observed
    assert metadata["requested"] == "jev-latest"
    assert metadata["identity_kind"] == "vendor_version_string"
    assert metadata["digest"] == hashlib.sha256(f"typesafe:{observed}".encode()).hexdigest()


def test_probe_preserves_http_failure(monkeypatch):
    def post(url, **kwargs):
        return httpx.Response(403, text="Forbidden", request=httpx.Request("POST", url))

    monkeypatch.setattr(heldout_run.httpx, "post", post)
    with pytest.raises(httpx.HTTPStatusError) as caught:
        heldout_run._live_typesafe_model(
            "https://api.typesafe.ai/v1", "test-credential", "jev-1.13.0"
        )
    assert caught.value.response.status_code == 403
    assert "test-credential" not in str(caught.value)
