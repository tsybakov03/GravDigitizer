from gravdigitizer.neighbor_values import Interval as I
from gravdigitizer.neighbor_values import Magnitude as M
from gravdigitizer.neighbor_values import (
    Path,
    reliable_adjacency,
    sign_domains,
    two_sided_consistency,
)


def test_anchor_neighbor():
    r = sign_domains([M("a", 35, -1), M("b", 35.5)], [I("a", "b", 1)])
    assert (
        r["b"]["value_evidence"] == -35.5
        and r["b"]["reason"] == "verified_neighbor_consistency"
    )


def test_no_guessed_sign():
    r = sign_domains([M("a", 35), M("b", 35.5)], [I("a", "b", 1)])
    assert r["a"]["alternatives"] == [-35.0, 35.0] and r["b"]["value_evidence"] is None


def test_geometric_neighbor_weak():
    r = sign_domains([M("a", 35, -1), M("b", 35.5)], [I("a", "b")])
    assert r["b"]["alternatives"] == [-35.5, 35.5]


def test_zero_real():
    r = sign_domains([M("a", 0), M("b", 0.5)], [I("a", "b", 1)])
    assert r["a"]["value_evidence"] == 0 and r["b"]["value_evidence"] is None


def test_user_negative_and_zero():
    r = sign_domains(
        [M("a", 35), M("b", 0), M("c", 35.5)], [I("a", "c", 1)], dataset_sign=-1
    )
    assert [r[x]["value_evidence"] for x in ("a", "b", "c")] == [-35.0, 0.0, -35.5]


def test_explicit_positive_conflict():
    r = sign_domains([M("a", 35, 1), M("b", 35.5)], [I("a", "b", 1)], dataset_sign=-1)
    assert (
        r["a"]["status"] == r["b"]["status"] == "conflict"
        and r["a"]["value_evidence"] is None
    )


def test_several_steps_verified():
    r = sign_domains([M("a", 35, -1), M("b", 37)], [I("a", "b", 4, True)])
    assert r["b"]["value_evidence"] == -37


def test_several_steps_unknown():
    r = sign_domains([M("a", 35, -1), M("b", 37)], [I("a", "b", 1)])
    assert r["a"]["status"] == r["b"]["status"] == "conflict"


def test_same_level_reversal():
    r = sign_domains([M("a", 35, -1), M("b", 35)], [I("a", "b", 1)])
    assert r["b"]["value_evidence"] == -35


def test_conflicting_anchors():
    r = sign_domains(
        [M("a", 35, -1), M("b", 35.5), M("c", 36, 1)], [I("a", "b", 1), I("b", "c", 1)]
    )
    assert all(v["status"] == "conflict" for v in r.values())


def test_unknown_magnitude():
    r = sign_domains(
        [M("a", 35, -1), M("b", None), M("c", 35.5, unique=False)],
        [I("a", "b", 1), I("a", "c", 1)],
        dataset_sign=-1,
    )
    assert r["b"]["value_evidence"] is None and r["c"]["value_evidence"] is None


def test_unverified_grid():
    r = sign_domains([M("a", 35.1)], [], dataset_sign=-1)
    assert r["a"]["value_evidence"] is None


def test_ambiguous_near_zero():
    r = sign_domains([M("a", 0.5, -1), M("b", 0.5)], [I("a", "b", 2)])
    assert len(r["b"]["alternatives"]) == 2


def p(i, y, grav=True):
    return Path(i, ((0, y), (55, y), (115, y), (180, y)), grav)


def pairs(a):
    return {frozenset((r["a"], r["b"])) for r in a}


def test_parallel_neighbor():
    r = reliable_adjacency([p("a", 0), p("b", 30)], max_distance=60)
    assert frozenset(("a", "b")) in pairs(r) and r[0]["verified_level_count"] is None


def test_intervening_contour():
    r = reliable_adjacency([p("a", 0), p("b", 30), p("c", 15)], max_distance=60)
    assert (
        frozenset(("a", "b")) not in pairs(r)
        and frozenset(("a", "c")) in pairs(r)
        and frozenset(("b", "c")) in pairs(r)
    )


def test_profile_barrier():
    r = reliable_adjacency(
        [p("a", 0), p("b", 30), p("profile", 15, False)], max_distance=60
    )
    assert not r


def test_crossing_pair():
    a = p("a", 0)
    b = Path("b", ((0, -20), (90, -20), (105, 10), (180, 20)))
    assert frozenset(("a", "b")) not in pairs(
        reliable_adjacency([a, b], max_distance=60)
    )


def test_transverse():
    b = Path("b", ((70, 10), (70, 100)))
    assert not reliable_adjacency([p("a", 0), b], max_distance=60)


def test_tied_ambiguous_overlap():
    r = reliable_adjacency(
        [p("a", 0), p("b", 30), p("other", 30, False)], max_distance=60
    )
    assert not r


def test_insufficient_support():
    b = Path("b", ((65, 30), (72, 30), (79, 30)))
    assert not reliable_adjacency([p("a", 0), b], max_distance=60)


def test_two_sided_consistency():
    r = reliable_adjacency([p("a", 0), p("b", 30), p("c", 60)], max_distance=70)
    q = two_sided_consistency("b", -35.5, {"a": -35, "c": -36}, r)
    assert q["status"] == "two_sided_geometry_and_value_consistency"
    assert two_sided_consistency("b", -35.5, {"a": -35}, r)["status"] == "abstain"
    assert (
        two_sided_consistency("b", -35.5, {"a": -35, "c": -35}, r)["status"]
        == "abstain"
    )


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in tests:
        f()
    print(len(tests), "synthetic sign/adjacency checks passed")


def _fixture(tmp_path, *, crs="EPSG:28420", explicit_positive=False):
    import csv
    import json

    import geopandas as gpd
    from shapely.geometry import LineString

    from gravdigitizer.apply_values import layer_fingerprint

    paths = {
        k: tmp_path / v
        for k, v in {
            "main": "native.gpkg",
            "review": "native.review.gpkg",
            "unmasked": "native.unmasked.gpkg",
            "report": "native.report.json",
            "values": "native.values_review.csv",
            "output": "audit.json",
        }.items()
    }

    def write(path, ys):
        gpd.GeoDataFrame(
            {
                "Id": list(range(1, len(ys) + 1)),
                "Z_mGal": [None] * len(ys),
                "Method": ["unassigned"] * len(ys),
                "LConf": [0.0] * len(ys),
            },
            geometry=[LineString([(0, y), (150, y), (400, y), (600, y)]) for y in ys],
            crs=crs,
        ).to_file(path, driver="GPKG")

    write(paths["main"], [0.0, 30.0, 60.0])
    write(paths["review"], [200.0])
    write(paths["unmasked"], [0.0, 30.0, 60.0, 200.0])
    fps = {k: layer_fingerprint(paths[k]) for k in ("main", "review", "unmasked")}
    classes = []
    rows = []
    for layer, count in [("main", 3), ("review", 1)]:
        for i in range(1, count + 1):
            main = layer == "main"
            idx = len(classes)
            val = (35 + (i - 1) * 0.5) if main else None
            raw = (
                ("+350" if explicit_positive else "-350")
                if i == 1 and main
                else ("355" if i == 2 and main else "360" if main else "")
            )
            e = (
                {
                    "region_index": idx,
                    "value": (val if raw.startswith("+") else -val)
                    if raw.startswith(("+", "-"))
                    else None,
                    "magnitude": val,
                    "sign_state": "ocr_explicit_sign"
                    if raw.startswith(("+", "-"))
                    else "unknown",
                    "confidence": 0.99,
                    "source": "rapid_ocr_review"
                    if raw.startswith(("+", "-"))
                    else "rapid_ocr_unsigned",
                    "text": raw,
                    "review_only": True,
                }
                if main
                else {}
            )
            klass = {
                "layer": layer,
                "Id": i,
                "candidate_index": idx,
                "accepted": main,
                "class_name": "gravity_candidate" if main else "ambiguous",
                "text_bridges": [{"region_index": idx}] if main else [],
                "hydro_action": "protected" if main else None,
                "provisional_label_evidence": e or None,
            }
            classes.append(klass)
            rows.append(
                {
                    "layer": layer,
                    "Id": i,
                    "candidate_index": idx,
                    "class_name": klass["class_name"],
                    "source_fingerprint": fps[layer],
                    "approved": False,
                    "approved_value": "",
                    "candidate_value": e.get("value"),
                    "magnitude": e.get("magnitude"),
                    "sign_state": e.get("sign_state"),
                    "raw_text": e.get("text"),
                    "candidate_source": e.get("source"),
                    "candidate_confidence": e.get("confidence"),
                    "region_index": e.get("region_index"),
                    "candidate_review_only": bool(e),
                    "Z_mGal": "",
                    "Z_method": "unassigned",
                }
            )
    with paths["values"].open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "maps": [
            {
                "status": "completed",
                "coordinate_space": "world",
                "gravity_review": True,
                "georef_approximate": False,
                "output_crs": crs,
                "input": "native.tif",
                "source_fingerprints": {k: fps[k] for k in ("main", "review")},
                "gap_ocr_review": {"unmasked_fingerprint": fps["unmasked"]},
                "output": paths["main"].name,
                "semantic_review_layer": paths["review"].name,
                "unmasked_audit_layer": paths["unmasked"].name,
                "values_review_csv": paths["values"].name,
                "label_convention": {
                    "implicit_decimal_places": 1,
                    "step": 0.5,
                    "scale": 1.0,
                },
                "semantic_classifications": classes,
                "text_regions": [
                    {
                        "anchor": {
                            "text": c["provisional_label_evidence"]["text"],
                            "confidence": 0.99,
                        }
                    }
                    for c in classes
                    if c["layer"] == "main"
                ],
            }
        ]
    }
    paths["report"].write_text(json.dumps(report))
    return paths


def _audit(paths):
    from gravdigitizer.neighbor_values import audit_neighbor_values

    return audit_neighbor_values(
        paths["report"],
        paths["main"],
        paths["review"],
        paths["values"],
        paths["unmasked"],
        paths["output"],
        unsigned_sign=-1,
        decimal_places=1,
        step=0.5,
        spacing_m=30,
        max_distance_m=100,
        min_inset_m=20,
    )


def test_adapter_fresh_output_and_preserves_sources(tmp_path):
    import hashlib
    import json

    paths = _fixture(tmp_path)
    hashes = {
        k: hashlib.sha256(v.read_bytes()).hexdigest()
        for k, v in paths.items()
        if k != "output"
    }
    result = _audit(paths)
    assert result["counts"]["unique_sign_evidence"] == 3
    assert result["signed_candidate_states"]["main:2"]["value_evidence"] == -35.5
    assert result["counts"]["both_labeled_pairs"] == 2
    assert all(
        v["verified_level_count"] is None for v in result["both_labeled_pair_checks"]
    )
    assert hashes == {
        k: hashlib.sha256(v.read_bytes()).hexdigest()
        for k, v in paths.items()
        if k != "output"
    }
    assert (
        json.loads(paths["output"].read_text())["operation"]
        == "read_only_no_Z_or_geometry_changes"
    )


def test_adapter_positive_conflict(tmp_path):
    paths = _fixture(tmp_path, explicit_positive=True)
    result = _audit(paths)
    assert result["signed_candidate_states"]["main:1"]["status"] == "conflict"
    assert result["signed_candidate_states"]["main:1"]["value_evidence"] is None


def test_adapter_refuses_stale_layer(tmp_path):
    import json

    import pytest

    paths = _fixture(tmp_path)
    report = json.loads(paths["report"].read_text())
    report["maps"][0]["source_fingerprints"]["main"] = "sha256:wrong"
    paths["report"].write_text(json.dumps(report))
    with pytest.raises(ValueError, match="fingerprints"):
        _audit(paths)
    assert not paths["output"].exists()


def test_adapter_refuses_mutated_csv_even_with_source_fingerprint(tmp_path):
    import csv

    import pytest

    paths = _fixture(tmp_path)
    with paths["values"].open() as f:
        rows = list(csv.DictReader(f))
    rows[0]["raw_text"] = "-999"
    with paths["values"].open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="differs from report"):
        _audit(paths)
    assert not paths["output"].exists()


def test_adapter_refuses_nonmetric_crs(tmp_path):
    import pytest

    paths = _fixture(tmp_path, crs="EPSG:4326")
    with pytest.raises(ValueError, match="projected CRS"):
        _audit(paths)
    assert not paths["output"].exists()


def test_adapter_refuses_overwrite(tmp_path):
    import pytest

    paths = _fixture(tmp_path)
    paths["output"].write_text("keep")
    with pytest.raises(ValueError, match="fresh"):
        _audit(paths)
    assert paths["output"].read_text() == "keep"


def test_adapter_expected_report_digest(tmp_path):
    import pytest

    from gravdigitizer.neighbor_values import audit_neighbor_values

    paths = _fixture(tmp_path)
    with pytest.raises(ValueError, match="expected bound version"):
        audit_neighbor_values(
            paths["report"],
            paths["main"],
            paths["review"],
            paths["values"],
            paths["unmasked"],
            paths["output"],
            unsigned_sign=-1,
            decimal_places=1,
            step=0.5,
            expected_report_sha256="0" * 64,
        )
    assert not paths["output"].exists()


def test_adapter_alternate_positive_not_flipped(tmp_path):
    import json

    paths = _fixture(tmp_path)
    report = json.loads(paths["report"].read_text())
    e = report["maps"][0]["semantic_classifications"][1]["provisional_label_evidence"]
    e["readings"] = [{"confidence": 0.99, "magnitude": 35.5, "text": "+355"}]
    paths["report"].write_text(json.dumps(report))
    result = _audit(paths)
    assert result["signed_candidate_states"]["main:2"]["status"] == "conflict"
    assert result["signed_candidate_states"]["main:2"]["value_evidence"] is None


def test_adapter_refuses_web_mercator(tmp_path):
    import pytest

    paths = _fixture(tmp_path, crs="EPSG:3857")
    with pytest.raises(ValueError, match="Web Mercator"):
        _audit(paths)
    assert not paths["output"].exists()


def test_adapter_refuses_report_sign_conflict(tmp_path):
    import json

    import pytest

    paths = _fixture(tmp_path)
    report = json.loads(paths["report"].read_text())
    report["maps"][0]["label_convention"]["unsigned_sign"] = 1
    paths["report"].write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Recorded sheet sign"):
        _audit(paths)


def test_adapter_stored_value_contradiction(tmp_path):
    import csv
    import json

    paths = _fixture(tmp_path)
    report = json.loads(paths["report"].read_text())
    report["maps"][0]["semantic_classifications"][0]["provisional_label_evidence"][
        "value"
    ] = 35.0
    paths["report"].write_text(json.dumps(report))
    with paths["values"].open() as f:
        rows = list(csv.DictReader(f))
    rows[0]["candidate_value"] = "35.0"
    with paths["values"].open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    r = _audit(paths)
    assert r["signed_candidate_states"]["main:1"]["status"] == "conflict"


def test_adapter_duplicate_bridge_claim_without_proposal(tmp_path):
    import json

    paths = _fixture(tmp_path)
    report = json.loads(paths["report"].read_text())
    report["maps"][0]["semantic_classifications"][-1]["text_bridges"] = [
        {"region_index": 1}
    ]
    paths["report"].write_text(json.dumps(report))
    r = _audit(paths)
    assert r["signed_candidate_states"]["main:2"]["status"] == "abstain"


def test_adapter_region_anchor_mismatch(tmp_path):
    import json

    paths = _fixture(tmp_path)
    report = json.loads(paths["report"].read_text())
    report["maps"][0]["text_regions"][0]["anchor"]["text"] = "-355"
    paths["report"].write_text(json.dumps(report))
    r = _audit(paths)
    assert r["signed_candidate_states"]["main:1"]["status"] == "conflict"
