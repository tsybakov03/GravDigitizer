# GravDigitizer

Automated candidate digitization of scanned geophysical contour maps using Python, computer vision and GIS. Exports isocontour lines with optional numeric gravity anomaly attributes; preserves geometric and label uncertainty. This is a reviewable digitizer, not a fully validated interpretation system.

**Version 0.2.1** adds an optional local RapidOCR review backend and a read-only vector quality audit (`qc`). Both preserve the existing uncertainty and manual-review safeguards.

## Install on Windows

Python 3.10+ (3.12 recommended) in PowerShell, from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ocr]"
.\.venv\Scripts\python.exe -m gravdigitizer --help
```

For automatic label detection, install the **Tesseract OCR** executable locally, add it to PATH and confirm `tesseract --version`. See the [official installation guide](https://tesseract-ocr.github.io/tessdoc/Installation.html). OCR is optional: `--no-ocr` and manual anchors work without it. No proprietary map or vector reference is transmitted to an external service. Windows CI is provided; this development run used Linux, not a verified Windows installation.

Linux/macOS: `python3 -m venv .venv`, then `.venv/bin/python -m pip install -e '.[dev,ocr]'` and `.venv/bin/python -m gravdigitizer ...`. Below, `gravdigitizer` assumes the virtual environment is activated or its executable is on PATH.

## Quick use

```text
gravdigitizer inspect maps --output output/inventory.csv
gravdigitizer digitize maps/rectified.tif --output output/contours.shp --target-crs EPSG:28420 --preview --export-anchors
gravdigitizer digitize maps --output output/batch --format gpkg --no-ocr
gravdigitizer evaluate output/contours.shp independent-reference.shp --tolerance-m 100 --output output/metrics.json
```

- **Inspect** existing TIFF inventory behavior is unchanged.
- **Digitize** supports TIFF, PNG, BMP and JPEG. One image produces `.shp` (keep `.shp`, `.shx`, `.dbf`, `.prj` and `.cpg` together) or `.gpkg`. Batch mode processes each raster independently; it does not fuse overlapping maps or original/rectified variants. Output filenames retain input extensions, e.g. `sheet.tif.shp`. Input/reference files are never altered. Existing generated vectors/reports are refused unless `--overwrite` is given. Corrupt and unbound files are recorded; a failed/skipped file doesn't abort another map. Exit codes: `0` all complete; `1` partial/failed map processing; `2` invalid arguments/inputs.
- **Evaluation** is independent; no vector reference is passed into raster inference. Report includes physical-distance-based length proximity, reference recall, label coverage and value matches; interpret metrics in light of incomplete reference coverage. Clip to a reviewed map footprint when appropriate.

Each digitization creates JSON with coordinate/projection provenance, working-image dimensions, warnings, candidate counts, labels/nulls and anchors. `--preview` creates a full working-resolution PNG with green assigned lines, orange unassigned lines, blue label anchors. `--export-anchors` saves anchor CSV for correction. Confidence fields are heuristic, not calibrated probabilities. Verify line extraction and OCR against the underlying map before scientific or engineering use.

## Georeferencing and scanned inputs

The program reads embedded georeferencing, explicit world files and available auxiliary XML. A valid coordinate transformation and known CRS are required for normal GIS export. Approximate world files are rejected unless explicitly requested via `--allow-approximate`. Unbound images can be digitized with `--allow-pixel`, in local pixel-center x=column/y=row increasing down, deliberately **no CRS**. Never assign a CRS to pixel coordinates merely to make them display in GIS.

For unbound scans with independent coordinate control, use `--gcps control.csv --crs EPSG:28420` (replace EPSG with the known correct CRS, not guessed). CSV:

```csv
col,row,x,y
100,100,20500000,7000000
300,100,20501000,7000000
100,300,20500000,6999000
```

GCPs describe zero-based **original** pixel centers, with known world coordinate units. Use ≥3 non-collinear control points, preferably well distributed; verify RMS in native CRS units and independent check points. `--world-file` also permits explicit single-image sidecar selection. When a georeferenced raster represents the same physical sheet, `--register-reference verified_sheet.tif` attempts robust image registration, and rejects unreliable or ambiguous results. `--register-directory` may search a directory of independently georeferenced candidate images; it's potentially expensive. Registration is attempted only if existing georeferencing is absent or approximate. `--target-crs` reprojects accepted geographic lines; it doesn't georeference an unbound scan.

The default maximum working dimension is 5000 pixels (long side); larger scans are resampled with their affine adjusted. Projective auxiliary transformations may be rectified. `--max-dimension 0` uses native resolution; this may use very large memory. For single-map ROI and manual anchors use the **working image** shown by `--preview`, not original coordinates after a warp/downsampling. Reuse identical settings on rerun.

## Contours and labels

Geometry tracing uses monochrome ink detection, frame and grid suppression, skeleton tracing and conservative gap linking. It produces candidates, not an infallible separation of isolines from roads, survey lines, text or map frames. Choose a manually reviewed ROI with `--roi X0 Y0 X1 Y1` in working pixels (exclusive upper bounds); adjust `--color-mode auto|dark|light`, `--min-length`, `--min-contour-confidence`, `--max-gap-px`, `--simplify-px`, `--no-auto-frame`, `--keep-grid` as needed.

OCR is conservative and may be sparse; it can also recognize non-contour map numbers. By default OCR candidates are recorded for review but **not assigned** to contour values. Verify legend and choose both OCR value range and step explicitly to enable automatic assignment, e.g. `--label-range LOW HIGH --label-step STEP`, using the actual map conventions. Printed numerical values are not automatically rescaled into mGal; choose `--label-scale FACTOR` and `--implicit-decimal-places N` only when verified from the legend. Unsigned OCR numbers are saved as **provisional magnitudes** (`source=ocr_unsigned`, original `text` retained) for review and never assigned automatically: if the sheet convention explicitly establishes that otherwise unsigned values are negative or positive, use `--unsigned-sign -1` or `--unsigned-sign 1`. Explicit printed signs are preserved. For example, on a confirmed negative sheet with omitted decimals and 0.5 mGal interval, configure `--implicit-decimal-places 1 --unsigned-sign -1 --label-range -50 -20 --label-step 0.5` if that exact range is verified. Manual anchors should already be literal signed physical mGal values. Default `--ocr-confidence 0.8`, and `--label-distance 30` pixels, can be tuned. To surface more unsigned, sign-unknown magnitudes for **manual review only**, use `--review-confidence 0.6`; the default is the accepted OCR threshold. This does not lower automatic assignment confidence, accept a low-confidence signed token, or guess its sign. Uncertain/unassigned values remain **null**, never zero. No automatic interpolation or fabricated elevations. A true anomalous feature should not be discarded simply because it has an unusual number.

Manual CSV/JSON anchors replace OCR and can be created by correcting the `--export-anchors` output using the full-resolution preview. The CSV schema (x=column, y=row, value in verified desired units) is:

```csv
x,y,value,confidence
85,50,-38.5,1
```

Run the same single-sheet settings with `--labels corrected.csv --overwrite`; avoid mixing working coordinate grids. Shapefile/GeoPackage fields: `Id`, nullable `Z_mGal` (the numeric label convention supplied/verified by the caller), `Conf` (geometry heuristic), `LConf` (label confidence), `Source`, `Method`. Open output alongside the source in QGIS, ArcGIS or Oasis montaj and review geometry/labels before using it as a numerical grid.

## Independent validation

```text
gravdigitizer evaluate output/contours.shp reference.shp --tolerance-m 50 --value-tolerance 0.01 --clip-raster maps/rectified.tif --output metrics.json
```

`--clip-raster` uses the full raster extent including blank border; for precise comparison use `--clip-bounds XMIN YMIN XMAX YMAX` or `--clip-polygon frame.json --clip-crs CRS` with the reviewed footprint. Polygon JSON is either `[[x1,y1],[x2,y2],...]` or GeoJSON Polygon. Both line layers require a known CRS, independent of the extraction. Value matching is meaningful only if both layers use the same verified units/convention. Proximity precision is not a false-positive rate if the reference is incomplete. Reference coverage and label coverage must accompany metrics. The user-provided archive and reference are not distributed with this repository.

## Tests

`python -m pytest -q` uses synthetic fixtures; CI runs on Ubuntu and Windows. No private raster or vector test fixture is installed or published. The project still requires quality checks on each new map style, including unbound scans without reliable control, complex legend text and adjacent sheet merging.

### Offline visual anchor editor

```text
gravdigitizer review maps/rectified.tif --output output/label-review.html --anchors output/contours.anchors.csv
gravdigitizer review maps/unbound.tif --output output/gcp-review.html --mode gcps --crs EPSG:28420
```

Open the generated HTML file in a local browser. It embeds the raster, never uses a network or server, and runs on a normal Windows web browser. It provides zoom, pixel cursor coordinates, point placement, value editing and CSV download. Imported OCR candidates start unchecked. A provisional unsigned OCR row is magenta and its approval checkbox remains disabled until you explicitly select the verified negative or positive sign; the CSV then contains the signed value in physical mGal. Only explicitly reviewed points are downloaded. Raw provisional anchor CSV cannot be fed directly to `--labels`; open it via `review`, check magnitude/decimal/sign against the scan, and download the approved manual CSV. Label mode uses the digitization working pixels (pass the same `--max-dimension`, `--gcps`/`--world-file`, `--crs` if applicable). GCP mode uses the original scan pixel-center coordinates even if the display was downsampled; enter independently measured world X/Y. Keep the HTML private when your source image is private.

### Select separate sheets and merge vector output

Create a JSON selection manifest with one exact input filename for each selected 1:50,000 sheet. Choose the independently georeferenced version if both original and rectified scans exist; exclude any overview or other-scale raster. Example:

```json
["sheet_a.tif", "sheet_b.png"]
```

```text
gravdigitizer digitize maps --manifest selected.json --output output/sheets --target-crs EPSG:28420 --format shp --preview --export-anchors
gravdigitizer merge output/sheets/sheet_a.tif.shp output/sheets/sheet_b.png.shp --output output/merged.shp --crs EPSG:28420
```

The merge is an explicit vector operation: concatenate the selected accepted sheets in one CRS, preserve source sheet/provenance and uncertain numeric labels, remove exact same-value duplicate traces unless `--no-deduplicate`, and do not infer missing values or silently mix pixel-only data. Optional `--join-tolerance METRES` is off by default; enable only after checking seams. A merge manifest can contain vector paths or explicit aliases `{ "path": "output/sheet_a.tif.shp", "sheet": "sheet_a" }`; paths are relative to the manifest. Use aliases when filenames contain versions or variants. Never merge overview and 1:50k sheets as if they were independent observations.

When a known reference uses encoded rather than physical mGal values, compare geometry as normal, and normalize attributes only with an explicitly verified conversion. For example, if reference `385` is confirmed to encode `-38.5 mGal`, `gravdigitizer evaluate prediction.shp reference.shp --reference-value-scale -0.1` adjusts comparison only; the original reference vector is unchanged. Do not select a scale or sign by fitting against the reference.

Per-sheet OCR calibration is optional in the digitize manifest. A plain string inherits CLI defaults; an object with `file` can override `unsigned_sign` (−1, +1, or null), `label_range`, `label_step`, `label_scale`, `implicit_decimal_places`, `use_ocr`, and `review_confidence`. For example, `[{"file":"negative_sheet.tif","unsigned_sign":-1,"label_range":[-50,-20],"label_step":0.5,"implicit_decimal_places":1},"unknown_sheet.tif"]`. Confirm each sheet’s sign and scale independently. An unknown sheet remains uncalibrated unless an applicable global convention is explicitly supplied. Raw labels must never be assumed negative merely because neighboring sheets are negative.

A digitize-manifest object may also supply **per-sheet verified geographic controls**: `crs` (explicit source CRS string), `gcps` (inline array of `[col,row,x,y]` / objects, or a CSV/JSON path relative to the manifest), `roi` (`[X0,Y0,X1,Y1]`, exclusive upper bounds in the **working raster**), and `max_dimension` (integer, `0`/`null` = native). These allow a batch to process separate formerly-unbound sheets with independent controls instead of guessing one transformation or crop for an entire archive. The GCP `col,row` refer to **original** scan pixel-center coordinates even if the working raster is resampled; the ROI refers to the resulting working image. Use `review --mode gcps` for independently known controls, and `review --mode labels` / preview for working-image positions. CRS is required for supplied GCPs (per sheet or explicitly inherited from CLI). Example (synthetic coordinates, not actual map controls):

```json
[
  {"file":"sheet_a.tif","crs":"EPSG:32650","gcps":[[0,0,500005,6999995],[100,0,501005,6999995],[0,100,500005,6998995]],"max_dimension":0,"roi":[0,0,160,140]},
  {"file":"sheet_b.tif","crs":"EPSG:32650","gcps":"controls/sheet_b.csv","max_dimension":2500},
  "already_georeferenced.tif"
]
```

Control paths are resolved relative to this manifest; inline/file GCPs undergo the same finite/non-collinear validation. The report records control source/count, working dimensions, requested ROI and size limit, and georeference provenance. Always verify the original map’s printed datum/projection, control locations and independent check points before trusting the resulting coordinates.

### Clip candidates to the independently verified map frame

Blank margins and neighboring-sheet ink can create misleading seam overlaps. Before merging, optionally clip each candidate layer to its **own original printed map frame**, with an explicitly verified polygon CRS. Do not derive the polygon from a comparison/reference vector to manufacture an accuracy score. Use a JSON coordinate ring or a GeoJSON Polygon/MultiPolygon (the following is only a synthetic coordinate example):

```json
[[500000, 7000000], [501600, 7000000], [501600, 6998600], [500000, 6998600]]
```

```text
gravdigitizer clip output/sheets/sheet_a.tif.shp --polygon controls/sheet_a_frame.json --polygon-crs EPSG:32650 --output output/clipped/sheet_a.shp --report output/clipped/sheet_a_clip.json
gravdigitizer merge output/clipped/sheet_a.shp output/clipped/sheet_b.shp --output output/merged.shp --crs EPSG:28420
```

The clip writes a new vector layer, keeps physical/unknown anomaly values and other attributes, generates unique child IDs with `ParentId`/`Part`, and records the mapping and clipping statistics in JSON (default `output.clip.json`). It will not overwrite source layers, supplied polygons, or existing outputs/reports. Check both resulting sheet edges before merge; clipping cannot repair an erroneous georeferencing transformation or validate anomaly labels.

### Read-only quality audit

```text
gravdigitizer qc output/merged.shp --output output/quality-audit.json --expect-sheet sheet_a --expect-sheet sheet_b
```

This produces JSON schema/geometry/topology diagnostics (duplicate IDs/geometries, malformed or missing values, short/long lines, crossings, near-coincident candidates, confidence flags and expected sheet coverage). The audit never deletes or edits contours. Distance checks require a metric projected CRS and are skipped otherwise. Set `--near-distance-m 0` to disable the near-coincidence check; adjust `--short-length-m`, `--long-length-m`, `--near-distance-m`, `--near-length-ratio` and `--confidence-threshold` for a reviewed map scale. Flags indicate candidates for manual investigation, not proven erroneous features.

### Optional local RapidOCR review backend

Install the opt-in CPU ONNX backend in Python 3.12 with `python -m pip install -e ".[rapid]"`. The default Tesseract behavior and dependencies are unchanged. Run:

```text
gravdigitizer digitize maps/sheet.tif --output output/rapid-review.shp --ocr-engine rapid --export-anchors --preview
gravdigitizer review maps/sheet.tif --output output/rapid-review.html --anchors output/rapid-review.anchors.csv
```

RapidOCR runs locally, with no external OCR service or transfer of map pixels. It is **review-only**, even if the sheet's calibrated range, step or sign convention is supplied. Every RapidOCR token is provisional (`rapid_ocr_review` for signed candidates; `rapid_ocr_unsigned` for magnitude with unresolved sign); raw text and engine provenance are preserved in JSON/CSV. Open the review HTML, verify each candidate on the map (select its sign explicitly when unknown), approve, and download a manual CSV for `--labels`. Raw provisional RapidOCR CSV is not accepted as manual inference input. Set `ocr_engine` per-file in a manifest to opt into RapidOCR for selected sheets; the default is `tesseract`.

A local development comparison of 20 manually centered/oriented historical label crops yielded 19/20 correct RapidOCR recognitions, versus 6/20 with Tesseract. This was an **isolated recognition test**, not full-sheet candidate detection or end-to-end contour/value validation, and should not be extrapolated to arbitrary maps or used to estimate final vector accuracy. Candidate grouping/localization and sign association still require review. The optional CI smoke tests installation/imports without running the model; actual Windows ONNX inference has not been verified by this Linux development run.
