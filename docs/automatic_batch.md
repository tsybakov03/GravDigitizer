# Completed-report automatic draft batch (experimental)

Run the existing `gravdigitizer digitize` semantic extraction first, with one original single-map report per sheet (`--max-dimension 0` and a saved GCP file when needed). Do not split or edit multi-map reports. This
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

To avoid entering digests manually, prepare an explicit policy file at the job
root, selecting raw/report paths and the exact directory containing original
extraction artifacts. Example:

```json
{
  "schema": 1,
  "merge_crs": "EPSG:32631",
  "sheets": [{
    "sheet": "example-A",
    "disposition": "merge",
    "calibration": null,
    "profile_review": false,
    "raw": "input/A.tif",
    "report": "extraction/A.report.json",
    "artifact_directory": "extraction",
    "gcps": null
  }]
}
```

Use a relative saved control filename in `gcps` if explicitly used. Optionally add
`"expected_raw_sha256": "<64 lowercase hex characters>"` to each sheet policy,
from an independently retained extraction-time raw digest; the helper refuses a
mismatch. If omitted, the helper binds only the raw bytes present now; a legacy
report cannot authenticate the original extraction raster. Report
artifact **basenames** are resolved only inside the declared artifact directory;
no external report pointers are followed. Choose the disposition and calibration
explicitly for every sheet. This command independently checks the original
all-null completed report and immutable source files with the existing batch
validator, computes exact SHA-256 digests and creates a fresh manifest only
when all inputs validate. It does not repair or approve uncertain sources:

```sh
python -m gravdigitizer.prepare_completed_manifest sheet-policy.json --output completed-manifest.json
```

Keep the policy and manifest in the same job-root directory, on a local
filesystem supporting exclusive hard links (e.g. NTFS on Windows); if unavailable,
the helper fails safely without publishing a manifest. Report basenames and saved
control paths are interpreted on the current operating system; no cross-OS
relocation guarantee is made. Windows device IDs such as `CON`, `NUL`, `COM1` and
`LPT9` are refused by the helper. The manifest binds
bytes present at preparation time; retain independently recorded original
digests for historical source authentication. No default sign or coordinate
system is guessed. Refused sources require independent investigation, not a
modified report or recomputed digests for edited geometry.

Alternatively, the complete manifest can be written manually. Generic illustrative
manifest (replace every digest placeholder with the actual file hash; each sheet
has its own files and unique ID):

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
geometry. For optical inference install the project `[ocr,rapid]` extras and local
Tesseract with English data; no online OCR is used.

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
