"""Frozen synthetic acceptance tests; no project or raw data."""

import copy
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from gravdigitizer.transect_preview import preview, write_preview


def sha(obj):
    return hashlib.sha256(
        json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    ).hexdigest()


def line(
    i,
    x,
    *,
    points=None,
    state="confirmed",
    z=None,
    verified=False,
    hazards=None,
    rejection=None,
    layer="main",
):
    p = points or [[x, 10], [x, 90]]
    return {
        "key": f"s/{layer}/{i}",
        "sheet": "s",
        "state": state,
        "points": p,
        "points_sha256": sha(p),
        "source_geometry_sha256": sha(["synthetic source", i, layer, p]),
        "existing_z": z,
        "value_verified": verified,
        "hazards": hazards or [],
        "rejection": rejection,
    }


def seal(s, r):
    s.pop("snapshot_sha256", None)
    s["snapshot_sha256"] = sha(s)
    r.update(
        expected_snapshot_sha256=s["snapshot_sha256"],
        expected_source_binding=s["source_binding"],
        expected_session_binding=s["session_binding"],
        expected_revision=s["revision"],
    )


def fixture(first="-35.0", last="-34.0", step="+0.5"):
    s = {
        "schema": "transect.snapshot.v1",
        "source_binding": "a" * 64,
        "session_binding": "b" * 64,
        "revision": 3,
        "sheet": "s",
        "inventory_complete": True,
        "grid": {"kind": "native_pixels", "width": 100, "height": 100},
        "candidates": [
            line(1, 20, z=first, verified=True),
            line(2, 50),
            line(3, 80, z=last, verified=True),
        ],
    }
    r = {
        "sheet": "s",
        "transect": [[5, 50], [95, 50]],
        "first": {
            "key": "s/main/1",
            "value": first,
            "physical_verified": True,
            "evidence": "synthetic left",
        },
        "last": {
            "key": "s/main/3",
            "value": last,
            "physical_verified": True,
            "evidence": "synthetic right",
        },
        "step": step,
        "attestations": {
            "monotonic_confirmed": True,
            "complete_visible_run_confirmed": True,
            "no_extrema_or_hachure_reversal_confirmed": True,
            "checked_all_crossings": True,
            "note": "synthetic monotone complete run",
        },
    }
    seal(s, r)
    return s, r


class Tests(unittest.TestCase):
    def accept(self, s, r, vals, keys=None):
        old = copy.deepcopy((s, r))
        out = preview(s, r)
        self.assertEqual((s, r), old)
        self.assertEqual(out["status"], "accepted_preview", out)
        self.assertFalse(out["automatic"])
        self.assertFalse(out["scientific_certification"])
        self.assertEqual([x["proposed_z"] for x in out["suggestions"]], vals)
        if keys is not None:
            self.assertEqual([x["key"] for x in out["suggestions"]], keys)
        return out

    def refuse(self, s, r, reason, do_seal=True):
        if do_seal:
            seal(s, r)
        old = copy.deepcopy((s, r))
        out = preview(s, r)
        self.assertEqual((s, r), old)
        self.assertEqual(out["status"], "refused", out)
        self.assertEqual(out["reason"], reason, out)
        self.assertEqual(out["suggestions"], [])
        self.assertTrue(all("proposed_z" not in e for e in out["events"]))
        self.assertFalse(out["automatic"])
        return out

    def test_ascending(self):
        s, r = fixture()
        out = self.accept(s, r, ["-35", "-34.5", "-34"])
        self.assertIsNone(s["candidates"][1]["existing_z"])
        self.assertEqual(out["suggestions"][1]["kind"], "hypothetical_for_null")

    def test_descending(self):
        s, r = fixture("-34", "-35", "-0.5")
        self.accept(s, r, ["-34", "-34.5", "-35"])

    def test_reverse(self):
        s, r = fixture()
        r["transect"].reverse()
        r["first"], r["last"] = r["last"], r["first"]
        r["step"] = "-0.5"
        self.accept(s, r, ["-34", "-34.5", "-35"], ["s/main/3", "s/main/2", "s/main/1"])

    def test_zero_and_positive(self):
        s, r = fixture("-0.5", "+0.5")
        s["candidates"][1]["existing_z"] = "0"
        seal(s, r)
        o = self.accept(s, r, ["-0.5", "0", "+0.5"])
        self.assertEqual(o["suggestions"][1]["existing_z"], "0")
        self.assertEqual(o["suggestions"][1]["kind"], "existing_match_preview")

    def test_working_grid(self):
        s, r = fixture()
        s["grid"]["kind"] = "working_pixels"
        seal(s, r)
        self.accept(s, r, ["-35", "-34.5", "-34"])

    def test_valid_vertex(self):
        s, r = fixture()
        s["candidates"][1] = line(2, 50, points=[[50, 10], [50, 50], [55, 90]])
        seal(s, r)
        self.accept(s, r, ["-35", "-34.5", "-34"])

    def test_ignored_nuisance(self):
        s, r = fixture()
        s["candidates"].append(
            line(
                4,
                35,
                state="rejected",
                layer="review",
                rejection={"class": "non_gravity", "note": "synthetic river"},
            )
        )
        seal(s, r)
        out = self.accept(s, r, ["-35", "-34.5", "-34"])
        self.assertTrue(
            any(
                x["key"] == "s/review/4"
                and x["kind"] == "ignored_rejected_nuisance"
                and x["rejection"]["note"] == "synthetic river"
                for x in out["events"]
            )
        )

    def test_noncrossing_pending(self):
        s, r = fixture()
        s["candidates"].append(line(4, 35, state="pending", points=[[35, 2], [35, 9]]))
        seal(s, r)
        self.accept(s, r, ["-35", "-34.5", "-34"])

    def test_missing_line(self):
        s, r = fixture("-35", "-33.5")
        self.refuse(s, r, "ANCHOR_STEP_COUNT")

    def test_extra_line(self):
        s, r = fixture()
        s["candidates"].append(line(4, 65))
        self.refuse(s, r, "ANCHOR_STEP_COUNT")

    def test_pending_deferred(self):
        for state in ("pending", "deferred"):
            with self.subTest(state=state):
                s, r = fixture()
                s["candidates"].append(line(4, 10, state=state))
                self.refuse(s, r, "UNDECIDED_CROSSING")

    def test_generic_rejected(self):
        s, r = fixture()
        s["candidates"].append(line(4, 35, state="rejected"))
        self.refuse(s, r, "REJECTION_NOT_PROVEN")

    def test_hazards(self):
        for h in ("hachure_reversal", "ambiguous"):
            s, r = fixture()
            s["candidates"][1]["hazards"] = [h]
            self.refuse(s, r, "CROSSING_HAZARD")

    def test_visual_attestation(self):
        for k in (
            "monotonic_confirmed",
            "complete_visible_run_confirmed",
            "no_extrema_or_hachure_reversal_confirmed",
            "checked_all_crossings",
        ):
            s, r = fixture()
            r["attestations"][k] = False
            self.refuse(s, r, "OPERATOR_ATTESTATION")

    def test_stale(self):
        for k, val in [
            ("expected_source_binding", "c" * 64),
            ("expected_session_binding", "d" * 64),
            ("expected_snapshot_sha256", "e" * 64),
            ("expected_revision", 2),
        ]:
            s, r = fixture()
            r[k] = val
            self.refuse(s, r, "STALE_BINDING", False)

    def test_snapshot_tampering(self):
        s, r = fixture()
        s["candidates"][1]["points"][0][0] = 51
        self.refuse(s, r, "SNAPSHOT_INTEGRITY", False)

    def test_points_tampering(self):
        s, r = fixture()
        s["candidates"][1]["points"][0][0] = 51
        self.refuse(s, r, "GEOMETRY_INTEGRITY")

    def test_duplicate_key(self):
        s, r = fixture()
        s["candidates"].append(copy.deepcopy(s["candidates"][1]))
        self.refuse(s, r, "DUPLICATE_KEY")

    def test_multiple_crossing(self):
        s, r = fixture()
        s["candidates"][1] = line(
            2, 50, points=[[45, 10], [45, 90], [55, 90], [55, 10]]
        )
        self.refuse(s, r, "REPEATED_CROSSING")

    def test_closed(self):
        s, r = fixture()
        s["candidates"][1] = line(
            2, 50, points=[[45, 10], [45, 90], [55, 90], [55, 10], [45, 10]]
        )
        self.refuse(s, r, "CLOSED_CROSSING")

    def test_tangent(self):
        s, r = fixture()
        s["candidates"][1] = line(2, 50, points=[[45, 20], [50, 50], [55, 20]])
        self.refuse(s, r, "NONTRANSVERSE")

    def test_shallow(self):
        s, r = fixture()
        s["candidates"][1] = line(2, 50, points=[[30, 49], [70, 51]])
        self.refuse(s, r, "NONTRANSVERSE")

    def test_overlap(self):
        s, r = fixture()
        s["candidates"][1] = line(2, 50, points=[[40, 50], [60, 50]])
        self.refuse(s, r, "NONTRANSVERSE")

    def test_candidate_endpoint(self):
        s, r = fixture()
        s["candidates"][1] = line(2, 50, points=[[50, 50], [50, 90]])
        self.refuse(s, r, "NONTRANSVERSE")

    def test_transect_endpoint(self):
        s, r = fixture()
        r["transect"][0] = [20, 50]
        self.refuse(s, r, "NONTRANSVERSE")

    def test_near(self):
        s, r = fixture()
        s["candidates"].append(line(4, "50.2"))
        self.refuse(s, r, "CROSSINGS_TOO_CLOSE")

    def test_coincident(self):
        s, r = fixture()
        s["candidates"].append(line(4, 50, layer="review"))
        self.refuse(s, r, "CROSSINGS_TOO_CLOSE")

    def test_intersection_elsewhere(self):
        s, r = fixture()
        s["candidates"][1] = line(2, 50, points=[[10, 10], [50, 50], [50, 90]])
        self.refuse(s, r, "SELECTED_INTERSECTION")

    def test_self_intersection(self):
        s, r = fixture()
        s["candidates"][1] = line(
            2, 50, points=[[40, 10], [60, 30], [40, 30], [60, 10], [50, 40], [50, 90]]
        )
        self.refuse(s, r, "SELF_INTERSECTION")

    def test_backtracking(self):
        s, r = fixture()
        s["candidates"][1] = line(
            2, 50, points=[[50, 10], [50, 30], [50, 20], [50, 90]]
        )
        self.refuse(s, r, "SELF_INTERSECTION")

    def test_known_conflict(self):
        s, r = fixture()
        s["candidates"][1]["existing_z"] = "-35"
        self.refuse(s, r, "KNOWN_Z_CONFLICT")

    def test_zero_conflict(self):
        s, r = fixture()
        s["candidates"][1]["existing_z"] = "0"
        self.refuse(s, r, "KNOWN_Z_CONFLICT")

    def test_anchor_wrong(self):
        s, r = fixture()
        r["first"]["key"] = "s/main/2"
        self.refuse(s, r, "ANCHOR_ORDER")

    def test_anchor_not_verified(self):
        s, r = fixture()
        r["first"]["physical_verified"] = False
        self.refuse(s, r, "ANCHOR_INVALID")

    def test_reverse_bad_step(self):
        s, r = fixture()
        r["step"] = "-0.5"
        self.refuse(s, r, "ANCHOR_STEP_COUNT")

    def test_step_invalid(self):
        s, r = fixture()
        r["step"] = "0.5"
        self.refuse(s, r, "STEP_INVALID")

    def test_unknown_sign(self):
        s, r = fixture("-0.5", "+0.5")
        r["last"]["value"] = "0.5"
        self.refuse(s, r, "ANCHOR_INVALID")

    def test_sheet(self):
        s, r = fixture()
        s["candidates"][1]["sheet"] = "other"
        self.refuse(s, r, "SHEET_MISMATCH")

    def test_grid(self):
        s, r = fixture()
        s["grid"]["kind"] = "blocked"
        self.refuse(s, r, "GRID_INVALID")

    def test_inventory(self):
        s, r = fixture()
        s["inventory_complete"] = False
        self.refuse(s, r, "INCOMPLETE_INVENTORY")

    def test_float(self):
        s, r = fixture()
        s["candidates"][1] = line(2, 50, points=[[50.0, 10], [50, 90]])
        self.refuse(s, r, "GEOMETRY_INVALID")

    def test_off_grid(self):
        s, r = fixture()
        s["candidates"][1] = line(2, 50, points=[[50, -1], [50, 90]])
        self.refuse(s, r, "GEOMETRY_INVALID")

    def test_duplicate_vertex(self):
        s, r = fixture()
        s["candidates"][1] = line(2, 50, points=[[50, 10], [50, 10], [50, 90]])
        self.refuse(s, r, "GEOMETRY_INVALID")

    def test_insufficient(self):
        s, r = fixture()
        del s["candidates"][1]
        self.refuse(s, r, "CROSSING_COUNT")

    def test_fresh_output(self):
        s, r = fixture()
        out = self.accept(s, r, ["-35", "-34.5", "-34"])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "separate preview"
            write_preview(out, p)
            self.assertEqual(
                json.loads((p / "transect_preview.json").read_text(encoding="utf-8")),
                out,
            )
            with (p / "transect_preview.csv").open(encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(
                [x["proposed_z"] for x in rows if x["kind"] == "hypothetical_for_null"],
                ["-34.5"],
            )
            before = {q.name: q.read_bytes() for q in p.iterdir()}
            with self.assertRaises(FileExistsError):
                write_preview(out, p)
            self.assertEqual(before, {q.name: q.read_bytes() for q in p.iterdir()})

    def test_refused_output(self):
        s, r = fixture()
        s["candidates"][1]["hazards"] = ["ambiguous"]
        out = self.refuse(s, r, "CROSSING_HAZARD")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "refused"
            write_preview(out, p)
            with (p / "transect_preview.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertTrue(rows)
            self.assertTrue(all(not row["proposed_z"] for row in rows))
            self.assertTrue(all(row["reason"] == "CROSSING_HAZARD" for row in rows))


if __name__ == "__main__":
    unittest.main()
