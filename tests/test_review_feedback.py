"""Synthetic source-bound optional whole-candidate feedback, no automatic labels."""

import csv
import json

import geopandas as gpd
import pytest
from test_automatic_batch import make_sheet, manifest
from test_candidate_review import _historical_draft

from gravdigitizer import candidate_review as cr
from gravdigitizer.restore_gaps import file_hash


def test_optional_feedback_resume_undo_and_snapshot(tmp_path):
    a, ap = make_sheet(tmp_path, "one")
    b, bp = make_sheet(tmp_path, "two", "pixel_only")
    c, cp = make_sheet(tmp_path, "three")
    m = manifest(tmp_path, [a, b, c])
    inputs = [m, *ap.values(), *bp.values(), *cp.values()]
    before = {p: file_hash(p) for p in inputs}
    job = cr.ReviewJob(m)
    folder = tmp_path / "feedback-session"
    k0, k1, k2, k3, k4, _ = sorted(job.candidates)
    s = cr.ReviewSession(job, folder)

    def decide(key, state="rejected", **kwargs):
        return s.decide(
            revision=s.state["revision"],
            key=key,
            state=state,
            value_verified=False,
            **kwargs,
        )

    def cls(key):
        return s.state["decisions"][key].get("rejection_class")

    try:
        decide(k0)
        assert s.state["schema"] == 1 and cls(k0) is None
        saved = s.state_path.read_bytes()
        s.close()
        s = cr.ReviewSession(job, folder)
        assert s.state_path.read_bytes() == saved
        rev = s.state["revision"]
        decide(k0, rejection_class="hydro_solid")
        assert s.state["schema"] == 2 and cls(k0) == "hydro_solid"
        assert s.state["decisions"][k0]["feedback_revision"] == rev + 1
        rev = s.state["revision"]
        decide(k0)
        assert s.state["revision"] == rev and cls(k0) == "hydro_solid"
        for state, tag in [
            ("rejected", "arbitrary"),
            ("rejected", True),
            ("rejected", []),
            ("confirmed", "text"),
            ("pending", "mixed"),
        ]:
            frozen = s.state_path.read_bytes()
            with pytest.raises(ValueError):
                decide(k0, state, rejection_class=tag)
            assert s.state_path.read_bytes() == frozen
        decide(k0, rejection_class="unknown")
        last = s.state["decisions"][k0]["feedback_revision"]
        decide(k0, "confirmed", rejection_class=None)
        assert cls(k0) is None
        s.undo(revision=s.state["revision"])
        assert (
            cls(k0) == "unknown"
            and s.state["decisions"][k0]["feedback_revision"] == last
        )
        s.undo(revision=s.state["revision"])
        assert cls(k0) == "hydro_solid"
        decide(k0, rejection_class=None)
        assert cls(k0) is None
        s.undo(revision=s.state["revision"])
        assert cls(k0) == "hydro_solid"
        decide(k1, rejection_class="mixed")
        decide(k2, rejection_class="unknown")
        decide(k3)
        decide(k4, "confirmed")
        saved = s.state_path.read_bytes()
        s.close()
        s = cr.ReviewSession(job, folder)
        assert s.state_path.read_bytes() == saved
        # Tampering must preserve safe refusal before any action.
        for name, change in (
            ("schema", lambda x: x.update(schema=1)),
            (
                "revision",
                lambda x: x["decisions"][k0].update(
                    feedback_revision=x["revision"] + 1
                ),
            ),
            ("wrong-state", lambda x: x["decisions"][k0].update(state="confirmed")),
        ):
            target = tmp_path / name
            target.mkdir()
            view = json.loads(saved)
            change(view)
            (target / "decisions.json").write_text(json.dumps(view))
            with pytest.raises(ValueError):
                cr.ReviewSession(job, target)
        result = s.export(revision=s.state["revision"])
        dest = folder / result["directory"]
        report = json.loads((dest / "review_export.json").read_text())
        fb = json.loads((dest / "review_feedback.json").read_text())
        assert report["schema"] == 2
        assert report["feedback"]["records"] == 4
        assert report["feedback"]["independent_validation_candidates"] == 1
        for key in ("json", "csv"):
            f = report["feedback"][key]
            assert file_hash(dest / f["path"]) == f["sha256"]
        rows = {r["key"]: r for r in fb["records"]}
        assert set(rows) == {k0, k1, k2, k3}
        assert rows[k0]["rejection_class"] == "hydro_solid"
        assert (
            rows[k1]["feedback_status"]
            == rows[k2]["feedback_status"]
            == "excluded_ambiguous"
        )
        assert (
            rows[k3]["rejection_class"] is None
            and rows[k3]["feedback_status"] == "unclassified"
        )
        assert all(
            r["pixel_truth"] is False and r["automatic_training_allowed"] is False
            for r in rows.values()
        )
        assert all(
            r["geometry_sha256"] == job.candidates[r["key"]]["geometry_sha256"]
            for r in rows.values()
        )
        with (dest / "review_feedback.csv").open(
            encoding="utf-8-sig", newline=""
        ) as fp:
            csvrows = {r["key"]: r for r in csv.DictReader(fp)}
        assert (
            csvrows[k3]["rejection_class"] == ""
            and csvrows[k2]["rejection_class"] == "unknown"
        )
        assert {p: file_hash(p) for p in inputs} == before
    finally:
        s.close()


def test_feedback_draft_zero_kept_and_hash_bound(tmp_path):
    m, out, paths = _historical_draft(tmp_path)
    job = cr.ReviewJob(m, out)
    folder = tmp_path / "feedback-draft"
    s = cr.ReviewSession(job, folder)
    try:
        s.decide(
            revision=0,
            key="a/main/1",
            state="rejected",
            value_verified=False,
            rejection_class="profile_grid",
        )
        result = s.export(revision=1)
        dest = folder / result["directory"]
        feedback = json.loads((dest / "review_feedback.json").read_text())["records"][0]
        assert (
            feedback["active_vector_sha256"]
            == job.sheets["a"].binding["draft_outputs"]["main.gpkg"]
        )
        assert (
            feedback["original_vector_sha256"]
            == job.sheets["a"].binding["sha256"]["main"]
        )
        assert (
            gpd.read_file(dest / "a/main_rejected_review_only.gpkg").Z_mGal.iloc[0]
            == 0.0
        )
        assert gpd.read_file(paths["main"]).Z_mGal.isna().all()
    finally:
        s.close()
