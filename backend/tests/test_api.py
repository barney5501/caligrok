"""End-to-end integration tests for FastAPI /api/v1/* and PDF /entities/* endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient

from caligo.api.app import create_app


def test_full_api_lifecycle(tmp_path: Path):
    app = create_app(data_dir=tmp_path / "models")
    client = TestClient(app)

    # 1. Health & Web UI root
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["offline"] is True
    assert client.get("/").status_code == 200

    # 2. Bootstrap demo model
    r = client.post("/api/v1/demo/bootstrap")
    assert r.status_code == 200
    demo_source = r.json()["sample_source_data"]

    # 3. Export portable TOML and re-import under a new revision (round-trip)
    exp = client.get("/api/v1/models/employee_management/export?format=toml")
    assert exp.status_code == 200
    assert "employee_management" in exp.text

    imp = client.post("/api/v1/models/import", json={"content": exp.text})
    assert imp.status_code == 201
    assert imp.json()["model"]["revision"] == 2

    # 4. Learn from CSV
    csv_text = "id,age,salary,dept\n" + "\n".join(
        f"{i},{25 + (i % 30)},{15000 + (i % 30) * 500},{'Eng' if i % 2 == 0 else 'QA'}"
        for i in range(1, 61)
    )
    lr = client.post(
        "/api/v1/models/learn",
        json={
            "model_id": "csv_learned",
            "entity_name": "staff",
            "format": "csv",
            "csv_text": csv_text,
            "privacy_profile": "balanced",
        },
    )
    assert lr.status_code == 201
    assert lr.json()["audit"]["passed"] is True

    # 5. Batch generate & stateless record-by-ID determinism
    g1 = client.post(
        "/api/v1/models/employee_management/generate",
        json={"seed": 2260, "counts": {"departments": 8, "employees": 15}},
    )
    assert g1.status_code == 200
    rec5_batch = g1.json()["data"]["employees"][4]

    rec5_api = client.get("/api/v1/models/employee_management/entities/employees/record/5?seed=2260")
    assert rec5_api.status_code == 200
    assert rec5_api.json()["record"] == rec5_batch

    # 6. PDF Mock API: /entities, /entities/{id}/generate?size=&seed=&age_gt=, /entities/{id}/config
    ents = client.get("/entities")
    assert ents.status_code == 200
    assert any(e["id"] == "employee_management:employees" for e in ents.json()["entities"])

    cond_gen = client.get("/entities/employee_management:employees/generate?size=12&seed=2260&age_gt=40")
    assert cond_gen.status_code == 200
    recs = cond_gen.json()["records"]
    assert len(recs) == 12
    assert all(rec["age"] > 40 for rec in recs)

    cfg = client.get("/entities/employee_management:employees/config")
    assert cfg.status_code == 200
    assert "fields" in cfg.json()["config"]

    # 7. Evaluate (offline & with source data)
    ev_off = client.post("/api/v1/models/employee_management/evaluate", json={"seed": 42, "sample_size": 50})
    assert ev_off.status_code == 200
    assert ev_off.json()["summary"]["overall_status"] == "PASS"

    ev_src = client.post(
        "/api/v1/models/employee_management/evaluate",
        json={"seed": 42, "sample_size": 100, "source_data": demo_source},
    )
    assert ev_src.status_code == 200
    assert ev_src.json()["mode"] == "source_vs_synthetic"
