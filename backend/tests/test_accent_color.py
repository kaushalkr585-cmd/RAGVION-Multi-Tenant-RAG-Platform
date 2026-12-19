"""Tests for persisted customizable accent_color preference."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_accent_color_default_update_validation_and_persistence(client: TestClient) -> None:
    # Default accent colour is White (#F1F1F1)
    prof = client.get("/api/v1/account/profile")
    assert prof.status_code == 200
    prefs = prof.json()["preferences"]
    assert prefs["accent_color"] == "#F1F1F1"

    # Lowercase valid hex normalizes to uppercase #RRGGBB and persists
    upd = client.put(
        "/api/v1/account/preferences",
        json={**prefs, "accent_color": "#6489b8"},
    )
    assert upd.status_code == 200, upd.text
    assert upd.json()["preferences"]["accent_color"] == "#6489B8"

    refetched = client.get("/api/v1/account/profile")
    assert refetched.status_code == 200
    assert refetched.json()["preferences"]["accent_color"] == "#6489B8"

    # Custom valid hex accepted
    custom = client.put(
        "/api/v1/account/preferences",
        json={**prefs, "accent_color": "#2D5A7B"},
    )
    assert custom.status_code == 200
    assert custom.json()["preferences"]["accent_color"] == "#2D5A7B"

    # Invalid hex values rejected with 422
    for bad in ("#FFF", "not-a-hex", "#ZZZZZZ", "#1234567"):
        res = client.put(
            "/api/v1/account/preferences",
            json={**prefs, "accent_color": bad},
        )
        assert res.status_code == 422, f"Expected 422 for {bad}, got {res.status_code}"

    # Reset back to White default
    reset = client.put(
        "/api/v1/account/preferences",
        json={**prefs, "accent_color": "#F1F1F1"},
    )
    assert reset.status_code == 200
    assert reset.json()["preferences"]["accent_color"] == "#F1F1F1"
