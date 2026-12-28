"""Source-bound adapter uses real ReviewJob and ReviewSession, never a queue subset."""

import json

import pytest
from test_automatic_batch import make_sheet, manifest

from gravdigitizer.candidate_review import ReviewJob, ReviewSession
from gravdigitizer.restore_gaps import file_hash
from gravdigitizer.review_transect_adapter import ReviewTransectAdapter


def test_bound_preview_refusal_export_and_stale_context(tmp_path):
    item, paths = make_sheet(tmp_path, "one", "pixel_only", offset=10)
    mp = manifest(tmp_path, [item])
    inputs = {p: file_hash(p) for p in (mp, *paths.values())}
    job = ReviewJob(mp)
    folder = tmp_path / "session"
    session = ReviewSession(job, folder)
    try:
        adapter = ReviewTransectAdapter(session)
        params = {
            "sheet": "one",
            "revision": 0,
            "binding": job.binding_hash,
            "display_grid": "native_pixels",
        }
        ctx = adapter.context(**params)
        assert ctx["count"] == 2  # complete main AND review inventory
        with pytest.raises(ValueError):
            adapter.context(**{**params, "display_grid": "working_pixels"})
        body = {
            **params,
            "context_sha256": ctx["context_sha256"],
            "transect": [[5, 15], [25, 15]],
            "first": {
                "key": "one/main/1",
                "value": "-0.5",
                "physical_verified": True,
                "evidence": "synthetic",
            },
            "last": {
                "key": "one/review/1",
                "value": "0",
                "physical_verified": True,
                "evidence": "synthetic",
            },
            "step": "+0.5",
            "attestations": {
                "monotonic_confirmed": True,
                "complete_visible_run_confirmed": True,
                "no_extrema_or_hachure_reversal_confirmed": True,
                "checked_all_crossings": True,
                "note": "synthetic only",
            },
        }
        before = session.state_path.read_bytes()
        out = adapter.preview(body)
        assert out["result"]["reason"] == "UNDECIDED_CROSSING"
        assert out["result"]["suggestions"] == []
        assert {e["key"] for e in out["result"]["events"]} == {
            "one/main/1",
            "one/review/1",
        }
        assert session.state_path.read_bytes() == before
        with pytest.raises(ValueError):
            adapter.export({**body, "expected_result_sha256": "0" * 64})
        result = adapter.export({**body, "expected_result_sha256": out["result_sha256"]})
        dest = folder / result["directory"]
        saved = json.loads((dest / "transect_preview.json").read_text())
        assert saved == out["result"]
        assert (dest / "transect_preview.csv").is_file()
        assert session.state_path.read_bytes() == before
        with pytest.raises(ValueError):
            ReviewTransectAdapter(session).preview(body)
        session.decide(
            revision=0,
            key="one/review/1",
            state="rejected",
            value_verified=False,
            rejection_class="profile_grid",
        )
        with pytest.raises(ValueError):
            adapter.preview(body)
        assert {p: file_hash(p) for p in inputs} == inputs
    finally:
        session.close()
