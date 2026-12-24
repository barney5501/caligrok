"""Saving edited entities back to a project's .caligo.toml files."""

import copy
import difflib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from caligo.api.app import create_app
from caligo.storage.project import ProjectRegistry

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "caligo" / "employee_management.caligo.toml"

SHOP = """\
# The shop.
model_id = "shop"
model_digest = "0000000000000000"
owner = "team a"  # not a key Caligo knows

[entities.orders]
count = 20  # keep small
dependencies = []

[entities.orders.fields.id]
type = "integer"
primary_key = true

# What was paid.
[entities.orders.fields.total]
type = "float"
min = 1
max = 500  # the limit

[entities.orders.fields.tax]
type = "float"

[entities.orders.fields.kind]
type = "categorical"
distribution = { kind = "categorical", categories = ["a", "b"], probabilities = [0.5, 0.5] }

[entities.orders.fields.size]
type = "categorical"

[entities.orders.fields.size.distribution]
kind = "categorical"
categories = ["S", "L"]
probabilities = [
    0.5,  # small
    0.5,
]

# How it is all recorded.
[metadata]
mode = "design"
created_at = "2026-01-01T00:00:00+00:00"
"""


@pytest.fixture
def folder(tmp_path):
    path = tmp_path / "caligo"
    path.mkdir()
    return path


def client_for(folder):
    return TestClient(create_app(registry=ProjectRegistry(folder)), base_url="http://127.0.0.1:8000")


def put(folder, name, text):
    (folder / f"{name}.caligo.toml").write_bytes(text.encode("utf-8"))
    return client_for(folder)


def load(client, model_id="shop"):
    response = client.get(f"/api/v1/models/{model_id}")
    assert response.status_code == 200, response.text
    return response.json()["model"]


def save(client, model, entity="orders", spec=None, **options):
    return client.put(
        f"/api/v1/models/{model['model_id']}",
        json={"model_digest": model["model_digest"], "entities": {entity: spec or model["entities"][entity]}},
        **options,
    )


def changed_lines(before, after):
    diff = difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=0)
    return [line for line in diff if line[:1] in "+-" and line[:3] not in ("+++", "---")]


def edited(folder, client, change, model_id="shop", entity="orders"):
    """Save the change and return the changed lines of the file."""
    path = next(folder.glob("*.caligo.toml"))
    before = path.read_text(encoding="utf-8")
    model = load(client, model_id)
    spec = copy.deepcopy(model["entities"][entity])
    change(spec)
    response = save(client, model, entity, spec)
    assert response.status_code == 200, response.text
    assert response.json()["model"]["entities"][entity] == spec
    assert load(client, model_id) == response.json()["model"]
    return changed_lines(before, path.read_text(encoding="utf-8"))


def without_digest(lines):
    return [line for line in lines if "model_digest" not in line]


def test_a_good_save_changes_only_the_edited_lines(folder):
    client = put(folder, "shop", SHOP)
    before = load(client)

    def change(spec):
        spec["fields"]["total"]["max"] = 250.0
        spec["fields"]["size"]["distribution"]["probabilities"] = [0.9, 0.1]

    lines = edited(folder, client, change)

    after = load(client)
    assert without_digest(lines) == [
        "-max = 500  # the limit",
        "+max = 250.0  # the limit",
        "-    0.5,  # small",
        "-    0.5,",
        "+    0.9,  # small",
        "+    0.1,",
    ]
    text = (folder / "shop.caligo.toml").read_text(encoding="utf-8")
    assert f'model_digest = "{after["model_digest"]}"' in text
    assert after["model_digest"] != before["model_digest"]
    assert after["revision"] == 1
    rows = client.get("/entities/orders/generate?size=50").json()["records"]
    assert all(row["total"] <= 250 for row in rows)
    assert [p.name for p in folder.iterdir()] == ["shop.caligo.toml"]


def test_keys_and_tables_are_added_and_removed_around_the_comments(folder):
    client = put(folder, "shop", SHOP)

    def add(spec):
        total = spec["fields"]["total"]
        total.update(nullable=True, null_rate=0.25, decimals=2)
        total["distribution"] = {**NORMAL, "mean": 100.0, "std": 5.0}

    assert without_digest(edited(folder, client, add)) == [
        "+nullable = true",
        "+null_rate = 0.25",
        "+decimals = 2",
        "+",
        "+[entities.orders.fields.total.distribution]",
        '+kind = "normal"',
        "+mean = 100.0",
        "+std = 5.0",
    ]

    def remove(spec):
        spec["fields"]["total"].update(distribution=None, decimals=None)

    lines = without_digest(edited(folder, client, remove))
    assert "-decimals = 2" in lines and "-[entities.orders.fields.total.distribution]" in lines
    assert all(line.startswith("-") for line in lines)
    text = (folder / "shop.caligo.toml").read_text(encoding="utf-8")
    for kept in ("# The shop.", 'owner = "team a"  # not', "# What was paid.", "# How it is all recorded."):
        assert kept in text


NORMAL = dict.fromkeys(
    ["mean", "std", "min", "max", "rate", "mu", "sigma", "bin_edges", "probabilities", "categories", "p_true"]
) | {"kind": "normal", "loc": 0.0}

COPULA = {
    "type": "gaussian_copula",
    "fields": ["total", "tax"],
    "correlation_matrix": [[1.0, 0.5], [0.5, 1.0]],
    "condition_field": None,
    "per_category_correlations": None,
}
CPT = {"type": "cpt", "parents": ["kind"], "target": "size",
       "table": {"a": {"S": 1.0, "L": 0.0}, "b": {"S": 0.0, "L": 1.0}}}
PER_CATEGORY = {
    "type": "conditional_distribution",
    "parent": "kind",
    "target": "total",
    "distributions": {name: {**NORMAL, "mean": mean, "std": 1.0} for name, mean in [("a", 10.0), ("b", 90.0)]},
}


def test_relationships_of_each_kind_are_added_edited_and_removed(folder):
    client = put(folder, "shop", SHOP)
    original = (folder / "shop.caligo.toml").read_text(encoding="utf-8")

    for added in (CPT, PER_CATEGORY, COPULA):
        edited(folder, client, lambda spec: spec["dependencies"].append(copy.deepcopy(added)))
    text = (folder / "shop.caligo.toml").read_text(encoding="utf-8")
    assert text.index("[[entities.orders.dependencies]]") > text.index("[entities.orders.fields.size.distribution]")
    assert text.index("# How it is all recorded.") > text.rindex("[[entities.orders.dependencies]]")

    def change(spec):
        cpt, per_category, copula = spec["dependencies"]
        cpt["table"]["a"] = {"S": 0.25, "L": 0.75}
        del cpt["table"]["b"]
        cpt["table"]["other one"] = {"S": 1.0}
        per_category["distributions"]["b"] = {**NORMAL, "kind": "uniform", "min": 1.0, "max": 2.0}
        copula["correlation_matrix"] = [[1.0, -0.2], [-0.2, 1.0]]
        copula["condition_field"] = "kind"
        copula["per_category_correlations"] = {"a": [[1.0, 0.9], [0.9, 1.0]]}

    edited(folder, client, change)
    edited(folder, client, lambda spec: spec["dependencies"].pop(1))  # the middle one
    edited(folder, client, lambda spec: spec["dependencies"].clear())

    # Back where it started, apart from the empty list and the refreshed digest.
    text = (folder / "shop.caligo.toml").read_text(encoding="utf-8")
    assert without_digest(changed_lines(original, text)) == ["-dependencies = []"]


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_the_example_keeps_its_layout(folder, newline):
    original = EXAMPLE.read_text(encoding="utf-8")
    client = put(folder, "shop", original.replace("\n", newline))

    def change(spec):
        cpt, per_category, copula = spec["dependencies"]
        cpt["table"]["QA"]["Junior"] = 0.5
        per_category["distributions"]["Mid"]["mean"] = 27000.0
        copula["fields"] = copula["fields"][:2]
        copula["correlation_matrix"] = [[1.0, 0.7], [0.7, 1.0]]

    lines = edited(folder, client, change, "employee_management", "employees")

    written = (folder / "shop.caligo.toml").read_bytes()
    assert written.count(b"\r\n") == (written.count(b"\n") if newline == "\r\n" else 0)
    assert without_digest(lines)[:4] == ["-Junior = 0.4", "+Junior = 0.5", "-mean = 26500.0", "+mean = 27000.0"]
    assert not [line for line in lines if line.startswith("+[")]


def test_saving_nothing_new_leaves_the_file(folder):
    client = put(folder, "shop", SHOP)

    assert save(client, load(client)).status_code == 200
    assert (folder / "shop.caligo.toml").read_text(encoding="utf-8") == SHOP


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda spec: spec["fields"]["total"].update(type="money"), "type"),
        (lambda spec: spec["fields"]["total"].update(reference="nowhere.id"), "not a field in this file"),
        (lambda spec: spec["fields"]["total"].update(null_rate=2), "null_rate"),
        (lambda spec: spec["dependencies"].append({**CPT, "target": "nope"}), "unknown field(s) nope"),
        (lambda spec: spec["dependencies"].append({**CPT, "table": {"a": {"S": -1.0}}}), "weights of 0 or more"),
        (lambda spec: spec["dependencies"].append({**COPULA, "correlation_matrix": [[1, 0.5], [0.2, 1]]}), "symmetric"),
        (
            lambda spec: spec["dependencies"].append({
                **COPULA,
                "fields": ["total", "tax", "id"],
                "correlation_matrix": [[1, 0.9, 0.9], [0.9, 1, -0.9], [0.9, -0.9, 1]],
            }),
            "contradict",
        ),
    ],
)
def test_an_invalid_change_is_refused_and_the_file_untouched(folder, change, message):
    client = put(folder, "shop", SHOP)
    model = load(client)
    change(model["entities"]["orders"])

    response = save(client, model)

    assert response.status_code == 422
    assert message in str(response.json()["detail"])
    assert (folder / "shop.caligo.toml").read_text(encoding="utf-8") == SHOP
    assert [p.name for p in folder.iterdir()] == ["shop.caligo.toml"]


def test_a_file_changed_on_disk_is_not_overwritten(folder):
    client = put(folder, "shop", SHOP)
    model = load(client)
    changed = SHOP.replace("count = 20", "count = 30")
    (folder / "shop.caligo.toml").write_text(changed, encoding="utf-8")
    model["entities"]["orders"]["count"] = 40

    response = save(client, model)

    assert response.status_code == 409
    assert "changed on disk" in response.json()["detail"]
    assert (folder / "shop.caligo.toml").read_text(encoding="utf-8") == changed


def test_a_comment_added_since_loading_is_kept(folder):
    client = put(folder, "shop", SHOP)
    model = load(client)
    (folder / "shop.caligo.toml").write_text("# new note\n" + SHOP, encoding="utf-8")
    model["entities"]["orders"]["count"] = 40

    assert save(client, model).status_code == 200
    assert (folder / "shop.caligo.toml").read_text(encoding="utf-8").startswith("# new note\n")


@pytest.mark.parametrize(
    "headers",
    [
        {"origin": "http://evil.example"},
        {"origin": "null"},
        {"origin": "http://127.0.0.1:9999"},
        {"sec-fetch-site": "cross-site"},
        {"host": "evil.example", "origin": "http://evil.example"},
    ],
)
def test_another_sites_page_cannot_save(folder, headers):
    client = put(folder, "shop", SHOP)
    model = load(client)
    model["entities"]["orders"]["count"] = 40

    assert save(client, model, headers=headers).status_code == 403
    assert (folder / "shop.caligo.toml").read_text(encoding="utf-8") == SHOP


def test_its_own_page_can_save(folder):
    client = put(folder, "shop", SHOP)
    model = load(client)
    model["entities"]["orders"]["count"] = 40
    headers = {"origin": "http://127.0.0.1:8000", "sec-fetch-site": "same-origin"}

    assert save(client, model, headers=headers).status_code == 200
    # No other site may ask the browser for permission to send it either.
    preflight = client.options("/api/v1/models/shop", headers={"origin": "http://evil.example"})
    assert "access-control-allow-origin" not in preflight.headers


def test_only_a_project_server_saves(tmp_path):
    client = TestClient(create_app(data_dir=tmp_path), base_url="http://127.0.0.1:8000")
    client.post("/api/v1/demo/bootstrap")
    model = load(client, "employee_management")

    assert client.get("/api/v1/models/employee_management").json()["editable"] is False
    assert save(client, model, "departments").status_code == 403
