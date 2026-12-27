# Completed-report automatic draft batch (experimental)

Run the existing `gravdigitizer digitize` semantic extraction first. This
separate entry point consumes the **original automatic all-null** GeoPackage
results, reports, masks and CSVs. It does not digitize the rasters again or
certify any contour as gravity. Manual references, approved/reviewed values and
restored/edited geometries are not inputs.

Place a JSON manifest at the local job root; all input paths must be relative
to it, with no symlinks or escapes. Record the SHA-256 of every exact source
file and all existing raster sidecars independently when extracting the
original data. A SHA is the lower-case 64-character hexadecimal file digest,
not a layer fingerprint or a placeholder. Supply exact saved GCP files when
used (legacy report GCP paths must resolve to that file relative to job root).
The source report must bind main, review and unmasked layer fingerprints and
the original review CSVs. Use a single-layer GPKG with standard extraction
schema.

Generic illustrative manifest (replace every digest placeholder with the
actual file hash; each sheet has its own files and unique ID):

```json
{
  "schema": 1,
  "merge_crs": "EPSG:32631",
  "sheets": [{
    "sheet": "example-A",
    "disposition": "merge",
    "calibration": null,
    "profile_review": false,
    "paths": {
      "raw": "input/A.tif",
      "report": "extraction/A.report.json",
      "main": "extraction/A.gpkg",
      "review": "extraction/A.review.gpkg",
      "unmasked": "extraction/A.unmasked.gpkg",
      "values": "extraction/A.values_review.csv",
      "gap": "extraction/A.gap_ocr_review.csv",
      "textmask": "extraction/A.textmask.png"
    },
    "sha256": {
      "raw": "RAW_SHA256", "report": "REPORT_SHA256",
      "main": "MAIN_SHA256", "review": "REVIEW_SHA256",
      "unmasked": "UNMASKED_SHA256", "values": "VALUES_SHA256",
      "gap": "GAP_SHA256", "textmask": "MASK_SHA256"
    },
    "sidecars": {}
  }]
}
```

Add `gcps` to both path and SHA maps for a file-backed GCP source. Include
every actual same-stem/appended raster sidecar basename and digest in
`sidecars`; an empty map is valid only if none exist.

Dispositions are explicit owner choices:
* `merge`: owner has independently verified georeferencing; the report must
  declare nonapproximate world coordinates and the vector and its report must
  have exactly the selected projected metre CRS. No implicit reprojection,
  seam joining, deduplication or frame clipping. Overlaps remain candidates.
* `pixel_only`: original pixel result without claimed geographic CRS, kept
  separate.
* `conflicting`: uncertain or conflicting georeferencing, kept separate.
  Neither unsafe disposition may request optional OCR or profile inference.

Default `calibration: null` preserves all unknown values. The one available
experimental optical policy, `"negative_decimal1_step0.5_zero"`, is opt-in
**only** for a series whose owner explicitly confirmed negative nonzero
values, implicit one decimal, 0.5 mGal step and genuine zero. It composes
`auto_values`; never select it simply because a map resembles another. Set
`profile_review: true` only for exact native verified metric sources to
generate the existing read-only interval audit. Neither option changes
geometry. For optical inference install the project OCR extra and local
Tesseract; no online OCR is used.

```sh
python -m gravdigitizer.automatic_batch manifest.json --output ./draft-output
python -m gravdigitizer.automatic_batch manifest.json --output ./draft-output --resume
```

The output must be a new directory inside the job root, not containing any
source artifacts. Existing output can be resumed only with matching input,
manifest, policy code and runtime hashes. Each sheet publishes a fresh main
GPKG plus optional reports and a bound `done.json`; its original source
report, raw, controls, review/unmasked geometry, CSV and mask remain external
immutable evidence (retain the original hierarchy). Unsafe sheets' main files
are copied byte-for-byte, never merged. The mosaic retains every eligible
candidate, assigns a global Id, and includes the existing merge provenance
sidecar mapping each output to its original sheet and Id. The final
`batch.json` is written only after all sheets and the mosaic validate.

On failure the command exits nonzero and does not report a complete batch.
Existing good sheet checkpoints remain. Inspect any leftover lock/stage or
incomplete mosaic before choosing a fresh output directory; the runner never
blindly deletes or overwrites it. Source modifications, stale outputs,
unsupported schema and mixed CRS refuse rather than silently produce a
partial mosaic. No numeric/geometry quality guarantee is implied by a
completed software run. Unknown values remain NULL and may dominate results.

V1 independently reproduces **native, nonrectified and nonresampled** metric
georeferencing for every merge source, even with no optional stage. Other
source types must be kept separate. The projection must be a suitable
projected metre CRS (not Web Mercator). Checkpoint hashes and semantic
revalidation detect stale and inconsistent files; they are not cryptographic
authentication against a person able to rewrite all manifests, source
reports and hashes. Retain independently recorded original digests.

The runtime record includes package code SHA-256s, Python/dependency versions
and the available Tesseract executable digest, but not every native linked
library, OS configuration or OCR language/model data file. This is operation
and source lineage reproducibility, not a promise of bit-identical numerical
results across platforms or runtimes.
