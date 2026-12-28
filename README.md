# GravDigitizer

Automated candidate digitization of scanned geophysical contour maps using Python, computer vision and GIS. Exports isocontour lines with optional numeric gravity anomaly attributes; preserves geometric and label uncertainty. This is a reviewable digitizer, not a fully validated interpretation system.

**Version 0.4.2 (experimental)** adds optional whole-candidate nuisance feedback and a conservative assisted numerical-transect preview, without automatic extraction or value changes. Version 0.4.1 adds exact historical unbound working-pixel images to the separate review mode. Version 0.4.0 added offline assisted candidate review, without changing automatic extraction or inference. Version 0.3.9 added a validated manifest-preparation helper and bilingual native-workflow quickstart. Version 0.3.8 added a reproducible completed-report automatic batch runner. Version 0.3.7 added a separate read-only survey-profile overlap audit. Version 0.3.6 added a separate opt-in automatic OCR **draft-value** pass for an explicitly confirmed calibration, without modifying candidate geometry. Version 0.3.5 added a read-only neighboring contour value audit; version 0.3.2 added optional gap-first local OCR review, with conflict and geometry safeguards. Version 0.3.1 added optional offline, independently verified hydrographic overlay evidence. Version 0.3.0 added opt-in gravity-line selection, OCR-supported numeric label separation/reconnection and hachure evidence/inference. The previous all-ink candidate extraction mode remains the default. Version 0.2.1 introduced local RapidOCR review and a read-only quality audit (`qc`).

## Install on Windows

Python 3.10+ (3.12 recommended) in PowerShell. For this development version, clone the `dot/complete-digitizer` branch rather than the older default branch, then run from the repository root:

```powershell
git clone --branch dot/complete-digitizer https://github.com/tsybakov03/GravDigitizer.git
cd GravDigitizer
```

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ocr,rapid]"
.\.venv\Scripts\python.exe -m gravdigitizer --help
.\.venv\Scripts\python.exe -c "import rapidocr, onnxruntime; print('RapidOCR imports available')"
```

The complete automatic-draft workflow uses the `[ocr,rapid]` extras and the **Tesseract OCR** executable locally. Add Tesseract to PATH, install its English language data and verify `tesseract --version` and `tesseract --list-langs` (look for `eng`). See the [official installation guide](https://tesseract-ocr.github.io/tessdoc/Installation.html). OCR is optional: `--no-ocr` and manual anchors work without it. No proprietary map or vector reference is transmitted to an external service. Windows CI is provided; this development run used Linux, not a verified Windows installation.

Linux/macOS: `python3 -m venv .venv`, then `.venv/bin/python -m pip install -e '.[dev,ocr,rapid]'` and `.venv/bin/python -m gravdigitizer ...`. Below, `gravdigitizer` assumes the virtual environment is activated or its executable is on PATH.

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

## Separate assisted candidate review (0.4.2)

```powershell
.\.venv\Scripts\python.exe -m gravdigitizer review-candidates completed-manifest.json --session review-work
# Optional: review the existing bound automatic draft, never rerun it
.\.venv\Scripts\python.exe -m gravdigitizer review-candidates completed-manifest.json --draft-output draft-output --session review-draft-work
```

A local browser on `127.0.0.1` shows exact native-source imagery and existing
whole candidate geometry. Confirm, reject, defer or revisit candidates, with
zoom, context overlay and atomic autosave to a separate session directory.
Source manifests, historical completed draft bindings, raw/sidecar/report and
vector hashes are verified; altered or unsupported sources are refused or
explicitly blocked. World-coordinate sheets still require native, nonrectified
and nonresampled georeferencing. Historical unbound pixel-only sheets with
exact recorded resize provenance are shown on their original **working-pixel
grid**, not native pixels; they remain unreferenced. If that grid cannot be
reproduced, the sheet is blocked and its candidates stay pending.
Geometry confirmation does not verify Z; existing numeric values may be
explicitly verified but are never changed, and NULL remains NULL. Export
creates fresh per-sheet/source-layer *assisted*, rejected and pending GPKGs
plus review provenance, preserving source geometry, attributes and CRS.
Optional rejection classes are exported separately as whole-candidate feedback, not pixel truth or automatic training. The numerical-transect preview checks a complete operator-verified monotone run between independently read signed endpoints at step 0.5. It refuses ambiguous or conflicting crossings and only exports a separate JSON/CSV preview; no Z or review decision changes.
Never treat assisted output as an automatic result or scientific certification.
No OCR dependency or external network is required for review itself. Keep
original artifacts and the same session folder for resume. Old anchor/GCP
`review` and automatic processing remain separate and unchanged.

[Подробная инструкция по режиму проверки (Windows, на русском)](docs/review_candidates_ru.md).
[Algorithm research and evaluation decisions](docs/algorithm_research.md).

## Reproducible completed-report automatic batch (experimental)

The separate `automatic_batch` module runs after extraction, not instead of
`digitize`. Select one original or rectified scan variant per physical sheet,
with independently verified controls. The completed-report runner requires
**one original report per map**, so run `digitize` separately for each sheet
(or use a singleton extraction manifest), not an aggregate multi-map report.
Use native resolution (`--max-dimension 0`); accepted merge inputs cannot be
resampled or projectively rectified. For example, from the job root:

```text
gravdigitizer digitize maps/A.tif --output extraction/A.gpkg --report extraction/A.report.json --max-dimension 0 --gravity-review --remove-label-text --gap-ocr-review --ocr-engine rapid --target-crs EPSG:32631 --preview
python -m gravdigitizer.prepare_completed_manifest sheet-policy.json --output completed-manifest.json
python -m gravdigitizer.automatic_batch completed-manifest.json --output draft-output
python -m gravdigitizer.automatic_batch completed-manifest.json --output draft-output --resume
```

If a sheet requires explicit controls, add `--gcps controls/A.csv --crs <verified-native-CRS>`
using a saved local GCP file (not inline coordinates); preserve its exact bytes
and original path. Use the same job root for extraction and batch preparation.
See the [Russian Windows quickstart](docs/quickstart_ru.md) for a complete example.

Replace the example CRS with the independently verified common projected
metre CRS. The second manifest binds each original completed report, exact
scan, controls/sidecars, candidate and review layers, mask and CSVs with
independently recorded SHA-256 digests. See the [complete manifest example and
limitations](docs/automatic_batch.md). Calibration defaults to null (never
guess values). Opt in to the fixed local automatic-value policy only for a
series whose owner explicitly confirmed that calibration. Profile overlap
audit is optional and read-only. Independent native georeference reproduction
is required for merge; pixel and conflicting sheets remain separate. The
mosaic retains every eligible candidate with source sheet and ID lineage,
without reprojection, deduplication, clipping or seam joins. The workflow
refuses stale input, mixed CRS and inconsistent checkpoints. Source evidence
remains external and unchanged, and the final completion marker appears only
after successful validation. Hashes detect inconsistent artifacts, not
coordinated forgery. A completed run is an experimental candidate draft, not
a scientific final map; values may remain entirely NULL.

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

`--simplify-px` reduces exported geometry vertices; semantic contour classification uses the unsimplified trace so changing output detail does not change the gravity-candidate decision.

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

Label metrics default to the `Z_mGal` field when present. For other schemas, select fields explicitly with `--prediction-value-field` and `--reference-value-field` (for example, `dg` in a manually digitized layer). Apply `--prediction-value-scale` or `--reference-value-scale` only for a separately verified encoding; a missing explicitly requested field is an error.

### Optional tangent-aware arclength support / Поддержка по касательной и длине

```text
gravdigitizer evaluate prediction.gpkg reference.gpkg --tolerance-m 25 --arclength-spacing-m 5 --arclength-angle-deg 20 --output metrics.json
```

This opt-in mode adds a nested `arclength_match` report without changing the existing geometry or label metrics. Canonically ordered line parts are sampled on a common arclength lattice; a pair needs both the specified distance and acute tangent-angle compatibility (default 20°). Maximum-cardinality bipartite matching permits each sample to count only once, limiting duplicate credit. Both inputs need known CRS metadata and comparison uses a local projected metre CRS, not Web Mercator; use independently verified georeferencing. Prediction/reference support and the harmonic measure are **reference support, not class precision on an incomplete reference**. A short part may have no sample; fragmentation and sampling phase can affect results. Nominal matched length is sample count × spacing, not exact continuous length or correct anomaly values. Label metrics remain separate proximity measures. The example spacing/tolerance are explicit evaluation choices, not calibrated accuracy. For memory safety the mode refuses more than 500,000 samples per layer or 4,000,000 spatial candidate edges before tangent filtering; choose a coarser spacing, smaller tolerance or verified clip explicitly, never silently approximate. No reference is passed into extraction.

**По-русски:** дополнительный режим включается явным `--arclength-spacing-m` (шаг отсчётов в метрах), `--tolerance-m` задаёт допуск расстояния, `--arclength-angle-deg` — допустимый угол между касательными (по умолчанию 20°). Максимальное взаимно-однозначное сопоставление не позволяет многократно зачесть одну эталонную точку. Требуется известная CRS обеих карт и локальная метрическая проекция, а не Web Mercator; привязка должна быть подтверждена отдельно. Результат в `arclength_match` — **поддержка относительно эталона, а не точность классификации при неполном эталоне**. Он чувствителен к шагу, коротким фрагментам и фазе отсчётов; значения поля не проверяет, старые метрики подписей остаются без изменений. При превышении 500 000 отсчётов на слой или 4 000 000 пространственных пар программа завершит оценку с понятным сообщением, без скрытого упрощения: явно увеличьте шаг, уменьшите допуск или ограничьте сравнение подтверждённой областью. Эталон не используется при автоматической оцифровке.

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

### Experimental gravity-only candidate selection (0.3.0)

The default `digitize` flow still traces **candidate ink geometry**; its output can include survey lines, roads, text and other non-gravity strokes. The optional `--gravity-review` mode is an experimental geometric/ink classifier, not a fully validated semantic interpretation. It saves the selected `gravity_candidate` lines in the requested main vector and all rejected valid traced lines in a separate `*.review.shp` or `*.review.gpkg` layer. Review lines retain null `Z_mGal`. The JSON report links every traced candidate to its output layer and `Id`, and records morphology reasons, uncalibrated confidence, direct label evidence, and text bridge geometry. Violet lines in the optional preview indicate the separate review layer; cyan lines show explicitly inferred hachure values, green lines direct labels, and orange unresolved main candidates. `--gravity-threshold` (0.5–0.95, default 0.65) adjusts the heuristic; a high threshold can discard true gravity contours from main into review.

```text
gravdigitizer digitize maps/sheet_a.tif --output output/semantic/sheet_a.gpkg --gravity-review --preview --export-anchors --max-dimension 3000
```

With `--remove-label-text`, OCR runs before tracing. Sheet-wide frame/grid detection and cleanup use the original ink, before subtracting any OCR glyph mask; a distant text proposal therefore cannot change these global grid hypotheses. This does not guarantee that the later graph tracing is unaffected by every mask. Only high-confidence numeric OCR-supported, isolated aligned original ink glyphs are suppressed. A `*.textmask.png` and JSON regions/anchors record what was actually suppressed, separately from proposed masks; manual click points never erase ink. The complete untouched extraction is retained as a separate nullable `*.unmasked.shp/gpkg` audit layer. Reconnection across a recognized region requires a unique bracketed pair of compatible line tangents; unsupported proposed masks are rejected (even if OCR is confident). If validation fails after reconsidering the mask, the pipeline uses the untouched extraction. This prevents a false OCR reading such as three real small loops mistaken for digits from erasing candidate geometry. The audit layer is never merged into the selected layer. No OCR value is assigned by nearest-line distance in semantic mode: a unique supported text bridge, trusted calibrated signed OCR and nonconflicting labels are required. Manual reviewed anchors remain supported. RapidOCR stays provisional, including explicit signs: no automatic value assignment. A unique validated bridge may nevertheless yield a contour-specific JSON `provisional_label_evidence` suggestion (signed value or null, magnitude, sign state, source, confidence, raw text and region index), explicitly `review_only`; it never seeds hachure values. The classifier and mask are opt-in; review the uncertain geometry and all numeric labels.

Hachure detection records candidate directions and tick evidence from original working raster ink. **Only a separately verified sheet's legend** may authorize `--hachure-convention decrease` or `increase` and a physical `--label-step`; otherwise no values are inferred. One-step inference requires a directly labeled enclosing contour, valid closed non-crossing nested contours, corroborating directions, and no competing intermediate line. Inferred values from directly trusted labels and source `hachure_inferred` are recorded separately and must be reviewed. A separate review-only channel may suggest one-step values from a uniquely bridged **signed RapidOCR** proposal under the same geometry/convention safeguards; this suggestion appears in JSON/CSV as `hachure_review_suggestion` with parent, seed, delta and rule, but **never** writes Z_mGal or cascades to neighboring contours. Ambiguous signs or unresolved nearby direct label evidence prevent the suggestion. Unknown signs and unsigned OCR values stay unresolved, not zero. Example for a sheet **independently confirmed** as negative with omitted decimal and 0.5 mGal step; do not copy this calibration onto other sheets blindly:

```text
gravdigitizer digitize maps/negative_sheet.tif --output output/semantic/negative_sheet.gpkg --gravity-review --remove-label-text --ocr-engine tesseract --unsigned-sign -1 --implicit-decimal-places 1 --label-scale 1 --label-range -50 -20 --label-step 0.5 --hachure-convention decrease --preview --export-anchors --max-dimension 3000
```

Hachure detection distances are working pixels, not automatically scaled when scans are resampled. Defaults are `--hachure-tick-px 4 22 --hachure-corridor-px 3`; set only after checking stroke size at the working resolution. Per-sheet manifest overrides include `gravity_review`, `gravity_threshold`, `remove_label_text`, `hachure_convention` (`"decrease"`, `"increase"` or null), `hachure_tick_px` (`[MIN,MAX]`) and `hachure_corridor_px`; specify local values only after reading that sheet's legend and controls. Keep the candidate review layer and masks separate from the merged selected vector. Confidence is heuristic, not calibrated accuracy; visual QA and an independently adjudicated test sample are required before using the main layer as final scientific data. In particular, winding river/shoreline strokes, thin survey features, and contour fragments with similar line morphology can still be confused with gravity contours, so the selected layer is not yet a certified gravity-only product. Partial overlap with a reference vector tests coverage of that reference, not complete precision.

#### Optional gap-first OCR proposal review (experimental)

Full-image OCR can miss numbers printed between interrupted contour strokes. `--gap-ocr-review` optionally runs local RapidOCR on small candidate gaps proposed by pairs of facing endpoints from the preserved **unmasked** working-raster geometry. It requires `--gravity-review --remove-label-text --ocr-engine rapid`, and cannot be combined with `--no-ocr` or `--labels`.

```text
gravdigitizer digitize maps/sheet_a.tif --output output/gap_review.gpkg --gravity-review --remove-label-text --ocr-engine rapid --gap-ocr-review --preview --export-anchors
```

This produces a separate `*.gap_ocr_review.csv` and JSON proposal report with working-raster pixel-center endpoints (not original scan pixels when resampled/rectified), bounding box, unmasked path indices and local unmasked feature IDs, exact unmasked vector fingerprint, recognized text, tentative signed value or unsigned magnitude, sign/calibration state, geometry/OCR evidence, acceptance/duplicate/conflict status, and `review_only=True`. Without explicit calibrated range and step, a physical signed candidate field stays empty; raw text and unverified magnitude remain for review. Unmasked IDs do **not** identify the main layer after tracing, masking and selection. The table deliberately has no main approval fields and cannot be passed to `apply-values`. Review proposals against the original scan, not by proximity alone. New proposals do not enter masks, reconnect geometry, alter candidate selection, assign `Z_mGal` or seed even provisional hachure values. They can provide only negative evidence: unresolved nearby gap readings or conflicting readings veto a hachure suggestion. They are separate from regular `*.anchors.csv` and `*.values_review.csv`. If a gap reading conflicts with an existing OCR bridge, including internally contradictory readings without an accepted anchor, preserve the raw evidence, mark that existing physical value suggestion as conflict/null and refuse hachure suggestions from it. Existing main/review/unmasked geometry is unchanged. Per-sheet manifest `gap_ocr_review: true` opts in only for that sheet.

A fresh real development-sheet comparison with the flag on/off retained exactly the same 195 main, 105 review and 311 unmasked feature IDs/geometries and byte-identical mask, with every Z_mGal null. Gap review yielded 10 extra candidates (4 signed readings, 6 unsigned), 2 duplicates and 2 conflicts; one existing physical bridge proposal became conflict/null. These are discovery counts, not manually verified value accuracy or additional digitized contours.

In tiled RapidOCR, overlapping margins provide glyph context but do not consume the owning tile's bounded candidate quota: triplets are filtered by the same half-open core ownership rule before applying the rank cap. Total group budget, ranking, normal OCR settings and gap-first geometry rules are unchanged.

Facing strokes and plausible digits do not certify gravity: survey/profile labels and unrelated numeric text can be recognized, even confidently. A small development case found additional provisional proposals but also a non-gravity text reading; no global value accuracy or gap recall has been established. This review-only feature is deliberately not automatic text removal or geometry reconstruction based on new gap readings.

#### Optional local hydrographic comparison (experimental)

Independent hydrographic vectors can help flag winding non-gravity strokes that morphology alone cannot distinguish. Provide a **local** `.gpkg`/`.shp`/`.geojson` of river centerlines or water polygons; only water boundaries and line segments participate, not filled water buffers. Remote links and VRT sources are not accepted; there is no network fetch in the CLI. Multi-layer GeoPackages require explicit selection of only the hydrographic layers, using repeated or comma-separated `--hydro-layer-name`. If layer metadata are missing, specify an independently verified `--hydro-source-crs`; it must agree with any declared CRS.

```text
gravdigitizer digitize maps/verified_sheet.tif --output output/hydro_trial.gpkg --target-crs EPSG:28420 --gravity-review --hydro-layer controls/local_water.gpkg --hydro-layer-name waterways --hydro-layer-name water_areas --hydro-georef-verified --preview
```

`--hydro-georef-verified` is an explicit declaration that this sheet's spatial alignment has been independently checked. No downgrade occurs for unknown, pixel-only or approximate geometry, absent verification, or a nonmetric comparison CRS. If output CRS is geographic, provide an appropriate local projected metre CRS with `--hydro-metric-crs`; metre units alone are not proof of suitable ground-distance scale (Web Mercator is not appropriate for this matching). Coordinate conversion uses verified native georeference and a best available, offline, non-ballpark operation; unknown operation accuracy or missing required grids means no hydro downgrade. The report records operations and nominal transformation accuracy, not the actual accuracy of the survey map. In batch, put `hydro_layer` (path relative to manifest), optional `hydro_layer_names` (array), `hydro_source_crs`, `hydro_metric_crs`, and `hydro_georef_verified: true` **only on verified sheets**; blanket CLI batch verification is refused. A missing flag yields an explicit abstention, not a presumed spatial match.

The heuristic tests a sustained directionally aligned run: within 75 m, sampled at 25 m, tangent difference at most 30°, at least 65% line coverage and a continuous run at least 300 m and half its length. It is not a buffer erase. A high-overlap candidate is moved from main to review (all original geometry preserved), never deleted. Any text-bridge evidence or direct assigned anomaly value protects that candidate from hydro downgrade, even if it overlaps a mapped river. Report JSON records layer metadata, exact source fingerprint, CRS, thresholds, overlap fraction/run length, matched source IDs, reason and pre/post layer/Id; `*.values_review.csv` contains the final correct layer/Id, confidence and hydro status for GIS review. A river alignment is evidence for review, not proof; sparse hydrography, changes since historic survey, CRS error, and real near-parallel gravity contours can all change the result. Disconnected hydrographic fragments may collectively form a sustained run under the current proximity/tangent test; it does not prove a connected river. Lack of a hydrographic match proves neither absence of a river nor that a line is gravity.

For **local interval evidence without a whole-parent downgrade**, run the separate command on an already extracted, georeferenced candidate layer:

```text
gravdigitizer hydro-review --input output/candidates.gpkg --hydro-layer hydro/local.gpkg --hydro-layer-name waterways --metric-crs EPSG:28420 --output output/hydro-intervals.gpkg
```

Choose an appropriate local projected metre CRS (not Web Mercator); a multi-layer candidate needs `--input-layer` and multi-layer hydro data needs repeated `--hydro-layer-name`. Existing safe offline coordinate-operation checks apply. The command uses the same fixed 75 m proximity, 25 m arclength sampling and 30° tangent rule, but saves every continuous aligned sample run at least 300 m long (optional explicit `--min-run-m`). No whole-parent coverage threshold is imposed. Each output geometry is a substring of its original projected candidate with parent Id/layer, arclength bounds, parent length/coverage, per-run source IDs, WKB and input fingerprints, `review_only=1`, and georeference status `not_independently_verified`. It includes no Z field or class decision. The fresh GPKG and `.gpkg.review.json` are separate proposals for GIS review, not data to substitute for the original contours. Disconnected hydro features may support the same run; the sample interval bounds are approximate evidence, not proof of hydrography or absolute positional accuracy. Nothing is cut, removed, relabeled, or assigned in the original candidate layer, including label-protected parents. No match is not proof of gravity. Choose independently sourced local data and preserve its license and attribution.


In a frozen independent holdout sheet, the optional overlay reduced sampled river hits from 22/32 to 9/32 at 25 m while retaining 38/39 positive contour points. Partial-reference length recall at 50 m changed from 91.15% to 90.74%; the reference is incomplete and these results are not map-wide precision or a clean-contour certification. No thresholds were tuned against that holdout.

When using OpenStreetMap-derived local data, identify the snapshot and coverage in your project and credit [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright) with the ODbL source. The program does not contain those data or send map pixels to a provider. Preserve attribution when sharing derived maps. Do not mix this optional evidence with the independently digitized gravity reference during inference, and do not claim a clean gravity-only layer without independent QA on held-out maps.

#### Read-only survey-profile overlap audit (experimental)

Survey profile lines can be nearly straight with repeated circular station dots, and an extracted gravity-contour candidate can accidentally follow one at a crossing. This optional, separate command detects **supported profile intervals**, and flags sustained directional overlaps on candidate features. It never removes, splits, reconnects, promotes, or changes any vector or `Z_mGal`. Neither the absence of a flag nor a high-confidence OCR value establishes that the whole candidate is an isocontour.

Run with an original, unchanged automatic all-null main GeoPackage or exact experimental automatic OCR draft GeoPackage, its matching completed single-map report, its exact native scan and sidecars. Require native, independently reproducible, nonrectified and nonresampled projected-metre georeferencing (not Web Mercator); separately confirm the SHA-256 digests of the original report and raster. A run with saved external GCP controls must also supply the exact GCP file and independently recorded SHA-256, including for a legacy report that lacks its GCP digest. Report path text is never used to open arbitrary control files. Existing user-reviewed, restored, merged or modified data cannot be used as automatic candidates. The output must be a fresh JSON, not a raster sidecar.

```text
python -m gravdigitizer.profile_review --main sheet.gpkg --report sheet.report.json --raw sheet.tif --expected-raw-sha256 RAW_HEX_SHA256 --expected-report-sha256 REPORT_HEX_SHA256 --output output/profile-audit.json
```

If the original extraction used saved external GCPs, add `--gcps control.csv --expected-gcps-sha256 GCP_HEX_SHA256`. Use the original filename and exact bytes from that run, not newly guessed coordinates. Current report, main vector and raw/GCP/sidecar hashes are bound before and after the audit. CRS transformation uses a known, offline, non-ballpark operation, and independent affine reproduction tolerates numerical-library rounding at most 0.1 mm at the four image corners, not a map accuracy adjustment.

The fixed experimental detector looks for a long near-linear ink axis, at least five compact periodically spaced station dots, and a visibly narrow connecting line. A radial ink-arm veto excludes many grid or contour crossings mistakenly resembling dots. The supported interval is limited to the observed station span. It flags only sustained, close directional overlap (fixed native-pixel distance, tangent and run-length thresholds), rather than all features in a buffer or all straight lines. Native pixel thresholds depend on scan scale/resolution and are not calibrated for arbitrary new map series.

The JSON records the axis, individual station evidence, source fingerprints, exact feature ID and geometry hash, raw overlap runs and **unioned arclength intervals** in native working pixel coordinates. Duplicate overlapping profile evidence does not inflate unique length or fraction. A flagged interval may represent only part of a mixed feature; a nonflagged feature may still contain profile ink. Development checks have found real profile-switch failures and spared nearby true contours, but also missed substantial profile portions and mixed paths. This is a conservative prioritization aid, not map-wide precision/recall evidence, a classification of all geometry, or a recommendation to delete the entire feature. Review the original raster and independently validate the final output before scientific use. No reference geometry is read.

#### Review numeric proposals directly in GIS, without retracing

Each semantic output has `*.values_review.csv`, one row per output feature, with `layer` and `Id` (join to the **matching** main or review layer; IDs are local to each layer), a provisional candidate value/magnitude/sign/source/confidence, and the actual written `Z_mGal` and method. The provisional and written value are deliberately separate. Source fingerprints bind rows to the exact vector file and its essential sidecars. Keep the original file unchanged while reviewing.

Copy the CSV for editing. On a main-layer row only, verify the contour and physical value on the input map, then set `approved=true` and type a signed decimal into `approved_value` (e.g. `-38.5`, `+12.0`, or `0`; preserve the literal sign when editing in a spreadsheet, using text format). Never mark a proposal as approved solely because OCR recognized it. Leave all other rows unapproved. Apply it to the original unchanged main layer:

```text
gravdigitizer apply-values output/semantic/sheet_a.gpkg --review reviewed_sheet_a.csv --output output/semantic/sheet_a_approved.gpkg
```

This writes a new vector and `*.applied_values.json` audit report; it does not retrace, reproject, or modify the original geometry. Unknown/duplicate IDs, non-main approvals, unverified fingerprint, malformed or unsigned positive approvals, and accidental overwrites are refused. Existing non-null values are protected unless you explicitly add `--replace-existing` after reviewing the correction. To avoid DBF truncation, GeoPackage input must be approved into a new GeoPackage; Shapefile input may be approved into GPKG or safe Shapefile output. The manual-review method and confidence mark human approval, not a measured error probability. Do not mix approval rows from sheets or layers; review the new file before merging.

### Automatic OCR draft values (experimental, explicit opt-in)

The default digitizer remains unchanged. This **separate** pass can populate a small subset of existing automatic main-layer `Z_mGal` values directly, without manual/agent approvals or copying reference geometry. It is not a scientific certification, and a valid run may assign **zero** values. Its fixed calibration is appropriate **only for the supplied series whose owner explicitly confirmed** negative nonzero anomalies, implicit tenths of a mGal, a 0.5 mGal interval, and genuine zero: printed `345` means −34.5 mGal, printed `000` means 0. The fixed three-glyph gate abstains on an isolated `0`; it does not fabricate a zero. Explicit positive signs, incompatible old calibration, off-step readings and contradictory raw OCR are vetoes. No assumed range or sign setting is applied to other maps or default extraction.

First run native-resolution `digitize` using an independently georeferenced sheet, local RapidOCR, `--gravity-review --remove-label-text --gap-ocr-review` and GeoPackage output. Keep the original unchanged main, review, unmasked, JSON, original unapproved values/gap tables, text mask, raster and all sidecars. Preserve the original saved GCP control file, if used, at the report path. Use the same working directory as extraction if the report contains relative paths. Install the optional OCR dependency (`pip install -e ".[ocr,rapid]"`) and an offline local Tesseract executable with the English model. No remote inference is used.

Calculate both SHA-256 digests from the exact original files (e.g. `sha256sum sheet.tif sheet.report.json` on Linux, `Get-FileHash sheet.tif,sheet.report.json -Algorithm SHA256` in PowerShell). Substitute those hex digests, including the actual input extension retained by the generated filenames:

```text
python -m gravdigitizer.auto_values --main sheet.gpkg --report sheet.report.json --raw sheet.tif --review sheet.review.gpkg --unmasked sheet.unmasked.gpkg --values sheet.values_review.csv --gap sheet.gap_ocr_review.csv --textmask sheet.textmask.png --output sheet_auto_draft.gpkg --output-report sheet_auto_draft.report.json --expected-raw-sha256 RAW_HEX_SHA256 --expected-report-sha256 REPORT_HEX_SHA256 --confirm-current-series-calibration
```

The pass requires an original all-null automatic main layer, exact source fingerprints and IDs, native nonrectified and nonresampled projected-metre georeferencing, an exact text mask and a unique actual bridge on an accepted gravity candidate. It rejects mixed/uncertain semantic paths, ambiguous hydro evidence, competing connector crossings, conflicting readings and stale sources. It never uses gap-only hypotheses, fills neighbors, retraces geometry, or reads a reference. Primary local RapidOCR confidence must be at least 0.95 and the raw gap/ink context must be valid. A separate local Tesseract check can corroborate an identical magnitude and orientation at >=0.80. When that reader abstains (but **never** when it conflicts), a uniquely isolated three-glyph group can support a weaker Rapid-only draft. The glyph check rejects any digit group whose reading-axis extent overlaps a source contour arm, even if the printed minus is absent. Such ambiguous evidence is withheld from both draft tiers. The glyph check can join two vertically adjacent fragments only when their horizontal overlap and combined shape are plausible and the pairing is unique; ambiguous fragment layouts still abstain. If the Tesseract executable is unavailable, that state is recorded explicitly and only the same weaker Rapid-only path may be used; it is not independent confirmation. Unexpected OCR errors still abort the pass. A printed symbol or numeric confidence alone does not establish a correct anomaly value.

Both tiers are explicitly marked `Method=auto_ocr_draft`; the new JSON report distinguishes `independent_optical` and `rapid_draft_095`, records source bindings and every accepted/withheld evidence record, and binds the output fingerprint. `LConf` records the primary OCR confidence, not calibrated value accuracy. Original IDs, coordinates, CRS, other attributes and unassigned values remain unchanged. The original approval CSV is preserved only as source evidence and is not an approval file for this new output. Existing files are never overwritten. Independent reference comparison, when available, belongs exclusively to post-processing QA; disagreements (including genuine zero) remain visible and are not overwritten from the reference.

Development and independent checks found that this conservative policy assigns very few values. An accepted draft is not proof of numeric accuracy, and the method may leave every independently annotated value unassigned. The resulting lines can still include false geometry and require independent validation before scientific use.

### Explicitly reviewed gap restoration (experimental, opt-in)

`apply-gap-restorations` is separate from value-only approval. It accepts a structured, independently reviewed JSON plan, **not** the gap OCR CSV. A [non-executable example plan](examples/gap_restoration.example.json) documents the fields. No approvals are generated automatically.

```text
gravdigitizer apply-gap-restorations gap_plan.json --output sheet_restored.gpkg
```

V1 accepts only two distinct whole main features at actual endpoints on one native, nonrectified and nonresampled independently georeferenced sheet, with explicit confirmed same-contour geometry and a signed physical value. The plan binds the original raster, its sidecars, reproduced working image, run report, gap table row, text mask, and all three GeoPackages by SHA-256. Paths in `source.paths` are relative to the plan file or absolute. The working-image hash is SHA-256 of `load_raster(raster).image.tobytes()` (no resampling); `gravdigitizer.restore_gaps.file_hash`, `row_hash` (CSV row read using UTF-8-sig), `geometry_hash`, and `gravdigitizer.apply_values.layer_fingerprint` compute the other digests. The source raster sidecars are keyed by file basename. If that original run used an external GCP CSV/JSON, the same saved control file is mandatory: add `source.paths.gcps` (path relative to the plan file or absolute) and `source.gcp_sha256` (its exact SHA-256 without a prefix). The restoration must reproduce the GCP count, source filename, exact native affine/dimensions/CRS and working image hash from the run, with no silent metadata fallback; `gravdigitizer.restore_gaps.reproduce_restoration_raster` is a read-only preflight. Existing v1 plans without GCPs still work. Inline controls, missing or different file, changed control points/affine, resampling, rectification and approximate georeferencing remain unsupported. New file-backed digitize runs record `gcp_input_sha256` for the exact parsed bytes and reject changed controls before vector export. Restoration also compares the fit RMSE to the report (absolute tolerance 0.000001 native CRS units). The independently recomputed affine permits machine rounding between numerical libraries (per coefficient: max of 0.00000001 and eight floating-point ULPs, capped at 0.0000001 native units); the stored report-to-plan affine check remains 0.00000001. Historical reports without a GCP digest require the original recorded file still accessible and byte-identical to the plan file; with no historical digest and no original file, restoration refuses and you must rerun digitize with saved controls to obtain a new bound report. Coordinate conversion uses the best available offline non-ballpark operation with known accuracy, or a pure same-datum projection conversion; unsafe or unknown operations are refused. Verify exact endpoint side and orientation-sensitive WKB, both whole features, actual printed label and sheet-specific physical calibration independently on the scan; an OCR reading by itself is not approval. The connector is explicitly drawn in working pixel-center coordinates within a reviewed corridor and original OCR crop, not generated by the command. No sign guessing, review-layer promotion, branch splitting, existing-value conflict, overlapping parents, or connector crossing main/review/unmasked barriers outside the label corridor is accepted. V1 deliberately rejects some valid crossings and complex interruptions; an unresolved gap must stay unresolved.

All operations are validated before writing a fresh single-layer GPKG. Coordinates of original vertices are preserved (parent orientation may reverse); unchanged features retain Id/attributes. Merged parent IDs are retired only from the new layer, and a deterministic new Id above the original maximum is assigned. The audit JSON binds source hashes, parent attributes, old/new IDs, connector, signed review and output fingerprint. Original main/review/unmasked and their approvals remain intact. Existing main review CSV is stale for the restored output. Method `manual_gap_restore` denotes explicit visual approval, not scientific certification. A Dot agent acting as a visual reviewer must identify itself as such; agent review is not owner approval. No automatic broad restoration or owner approval is implied.

### Read-only neighboring contour value audit (experimental)

Use the original, unchanged GeoPackages, automatic JSON report, and unapproved value-review CSV from a semantic run with gap OCR. This optional module only audits existing candidate magnitudes and signs; it does not retrace, edit, approve, or write any contour value.

```text
python -m gravdigitizer.neighbor_values --report sheet.report.json --main sheet.gpkg --review sheet.review.gpkg --values-csv sheet.values_review.csv --unmasked sheet.unmasked.gpkg --output sheet.neighbors.json --unsigned-sign=-1 --decimal-places=1 --step=0.5
```

The example is appropriate **only for a map series whose owner has independently confirmed negative nonzero anomaly values, implicit tenths of a mGal, a 0.5 mGal contour interval, and actual zero as zero**. Thus a uniquely associated magnitude token `350` is a provisional `−35.0 mGal` candidate, not `+35.0`; an explicitly positive printed token conflicting with that calibration is flagged, not silently flipped. A different series must supply its own verified calibration. Existing contradictory run configuration, multiple OCR readings, ambiguous bridge ownership or inconsistent stored sign/value evidence is rejected or left unresolved.

The audit checks common projected metre coordinates (not Web Mercator), exact main/review/unmasked fingerprints, report candidate IDs and unique bridge claims, source-region anchors, and the bound unapproved OCR review rows. Source SHA-256 values are checked before and after the audit. Optionally add `--expected-report-sha256 <known-report-digest>` to verify an independently recorded exact report version. It reads no reference contour data and makes no network requests. The output must be a new JSON path.

Neighbor candidates are identified by reciprocal first-hit local normal transects, opposing/parallel portions and consistent tangents, with every main/review path retained as a potential geometric obstacle. Crossings, intervening traced paths, ambiguous hits and insufficient reciprocal support are not considered reliable neighbor evidence. Optional `--spacing-m`, `--max-distance-m` and `--min-inset-m` control sampling and reach in projected metres. Geometry alone cannot prove that the extraction contains every original contour level. Therefore the command reports weak adjacency, same-level possibilities (e.g. reversal/saddle), one-step compatibility, possible multiple levels or OCR errors, and unresolved signs, but does **not** fill missing magnitudes or assert that neighbor pairs differ by exactly one step. The general sign-domain solver supports trusted step-count constraints when independently established; this audit does not manufacture those constraints from proximity.

In a local development sheet, 12 eligible provisional magnitude rows yielded two both-labeled weak geometric neighbor pairs compatible with the 0.5 mGal interval. This is diagnostic evidence on that sheet, not measured automatic value accuracy or complete-map validation. `Z_mGal`, geometry, original report and review layers remain unchanged. The resulting audit is not an approval file.

### Русская инструкция: экспериментальный режим изоаномалий

По умолчанию программа по-прежнему выделяет **все геометрические кандидаты из изображения**, включая возможные посторонние штрихи. Ключ `--gravity-review` включает экспериментальный отбор вероятных изоаномалий: основной файл содержит только отобранные линии, а `*.review.gpkg`/`*.review.shp` — остальные кандидаты (не удаляются). В отчёте JSON есть идентификаторы обоих слоёв, причины отбора и оценка уверенности; фиолетовые линии на превью относятся к слою проверки. Это не гарантированное распознавание именно гравиметрических изоаномалий: извилистые реки и береговые линии, похожие по форме картографические штрихи и фрагменты контуров могут ошибочно попасть в основной слой. Сравнение с неполным эталоном оценивает совпадение только на его покрытии, а не полную точность результата.

`--remove-label-text` позволяет маскировать проверяемые OCR-группы изолированных цифровых штрихов и соединять разрыв только при геометрическом подтверждении с обеих сторон. Рамка листа и координатная сетка определяются по исходным штрихам до применения маски OCR, чтобы далёкая подпись не меняла глобальную гипотезу о сетке; последующее соединение рёбер графа всё равно требует контроля. Отдельная маска `*.textmask.png`, координаты восстановленных разрывов и полный набор геометрии до маскирования (`*.unmasked.gpkg`/`*.unmasked.shp`) сохраняются. Неподтверждённая маска не применяется; если после повторной проверки связность теряется, используется исходная геометрия без маски. Аудитный слой не объединяется с основным. Значение OCR в этом режиме прикрепляется не просто к ближайшей линии, а только при уникальной подтверждённой связи с разрывом и проверенной калибровке; RapidOCR остаётся предложением для ручной проверки: при уникальной связи с восстановленным разрывом JSON `provisional_label_evidence` показывает предложенное подписанное значение либо только модуль (если знак неизвестен), исходный текст, источник и уверенность. Оно не попадает в `Z_mGal` и не служит опорой для достраивания по бергштрихам. Без подтверждения знак и значение остаются неизвестными, а не нулевыми.

Направление бергштрихов проверяется по оригинальным штрихам. При подтверждённом направлении убывания подписанного поля и шаге 0.5 мГал можно указать `--hachure-convention decrease --label-step 0.5`; без этой явной настройки значения не достраиваются. Даже с ней допустим только один шаг от непосредственно подписанной вложенной линии, при согласованном направлении и отсутствии промежуточного контура. Для уникальной предварительной подписанной подсказки RapidOCR отдельный режим может предложить соседнее значение на проверку (`hachure_review_suggestion` с исходной опорой и шагом), но не записывает его в `Z_mGal` и не использует его для следующей линии. Пример команды выше с `--unsigned-sign -1 --implicit-decimal-places 1 --label-scale 1 --label-range -50 -20` допустим только для листа, где отрицательный знак, десятичная запись и диапазон подтверждены отдельно. Не назначайте такой знак всем листам автоматически. Проверяйте полученные линии и значения на исходном скане, обрезайте по собственной рамке каждого листа и объединяйте только проверенные слои.

**Дополнительная проверка чисел в разрывах:** `--gap-ocr-review` совместно с `--gravity-review --remove-label-text --ocr-engine rapid` ищет пропущенные цифры в локальных окнах между подходящими концами исходных штрихов. Предложения идут только в отдельный `*.gap_ocr_review.csv` и JSON, с пиксельными координатами и идентификаторами слоя до маскирования. Это не Id основного слоя, таблицу нельзя подавать в `apply-values`. Новые предложения не меняют геометрию, маску или `Z_mGal`; при конфликте чтений с имеющимся OCR физическое предложение отмечается неопределённым. Даже уверенно распознанная подпись профиля может не относиться к изоаномале, поэтому проверка по исходной карте обязательна.

**Ручное восстановление проверенного разрыва:** отдельная экспериментальная команда `gravdigitizer apply-gap-restorations план.json --output восстановлено.gpkg` принимает только явно утверждённый структурированный JSON (см. [неисполняемый пример](examples/gap_restoration.example.json)), а не таблицу OCR. Необходимо проверить на исходном скане обе линии целиком, фактические концы, принадлежность одной изоаномале, коридор соединения и подписанное физическое значение. Программа проверяет точные отпечатки исходных слоёв/скана/отчёта/строки OCR, координаты и топологию. Сохраняет вершины исходных линий, присваивает новой линии новый Id и пишет аудит; исходные слои не изменяются. Смешанные ветви, линии слоя проверки и пересечения не восстанавливаются автоматически, конфликт значений запрещён. Режим ограничен исходным непреобразованным растром и GPKG. Если исходная привязка получена из внешнего сохранённого файла опорных точек, дополнительно обязательны `source.paths.gcps` и `source.gcp_sha256`: должны воспроизводиться количество точек, исходный аффинный трансформ, СК, размеры и рабочие пиксели. Подмена привязки или переход к метаданным растра запрещены. Новый отчёт записывает точный `gcp_input_sha256` разобранного файла и проверяет, что он не изменился до экспорта; при восстановлении также проверяется RMSE привязки. Без исторического хеша необходимо иметь доступ к исходному файлу точек по пути из отчёта. Если его нет, восстановление запрещено: заново выполните digitize с сохранёнными точками и новым отчётом. Непроверенные/приближённые операции пересчёта СК также запрещены.

**Проверка по независимой гидрографии:** если привязка листа подтверждена отдельно, локальный файл `.gpkg`/`.shp`/`.geojson` водотоков/границ воды можно подключить через `--hydro-layer water.gpkg --hydro-georef-verified` (в многослойном источнике явно укажите нужные слои, например `--hydro-layer-name waterways,water_areas`; сетевые/VRT-источники не разрешены). Сравнение идёт в метрической проекции по протяжённому совпадению направления, а не удалением всего в буфере. Совпадающие неподписанные линии переводятся в слой проверки, не исчезают; линии с подтверждённым текстовым разрывом или прямым значением защищены. Привязка без подтверждения, пиксельные данные и приближённая привязка не используются для отбора. Пересчёт координат выполняется локально проверенной операцией без ballpark-приближений; при неизвестной точности операции или недоступных сетках гидрографию не применяют. Web Mercator не подходит для такого сравнения. Даже раздельные фрагменты гидрографии могут образовать серию совпадений; это не доказывает непрерывное русло. В пакетном манифесте `hydro_georef_verified` указывается отдельно на проверенных листах. Неполная современная гидрография и исторические различия не позволяют считать отсутствие совпадения доказательством изоаномалии. Для данных OSM указывайте [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL и дату/границы локального набора. Программа не скачивает данные по сети и не отправляет исходные карты во внешний сервис.

Для проверки значений в ГИС используйте `*.values_review.csv`: `layer` и `Id` связывают строку с конкретным слоем; `candidate_value` — предложение, `Z_mGal` — фактически записанное значение. Скопируйте таблицу, проверьте исходный скан, для подтверждённой строки основного слоя (`main`) задайте `approved=true`, в `approved_value` внесите подписанное число (например `-38.5`, `+12.0` или `0`; положительный плюс сохраните в текстовом формате). После этого `gravdigitizer apply-values исходный.gpkg --review проверено.csv --output подтверждённый.gpkg` создаёт новый вектор, не перерисовывая геометрию. Слой должен быть тем же неизменённым исходным файлом, к которому привязана таблица. Неподтверждённые или конфликтующие значения в Z_mGal не попадают; замена уже записанного значения требует отдельного `--replace-existing` после проверки.

**Пакетный запуск по готовым отчётам (0.3.9, экспериментально):** сначала
выполните `digitize` отдельно для каждого листа при нативном разрешении
(`--max-dimension 0`), с оригинальным отдельным JSON-отчётом. После явного выбора
политики листов используйте `python -m gravdigitizer.prepare_completed_manifest
sheet-policy.json --output completed-manifest.json`, затем отдельную команду
`python -m gravdigitizer.automatic_batch completed-manifest.json --output draft-output`.
[Пошаговое руководство для Windows](docs/quickstart_ru.md),
[пример манифеста и описание проверок](docs/automatic_batch.md). Манифест
связывает исходные растр, отчёт, файлы привязки, векторные слои, маску и CSV
по заранее записанным SHA-256. По умолчанию значения остаются неизвестными;
автоматическая калибровка только явно подтверждённая для данной серии.
В общую мозаику попадают только листы с независимо воспроизводимой нативной
метрической привязкой в одной CRS; пиксельные и конфликтные листы хранятся
отдельно. Нет автоматического перепроецирования, обрезки, удаления дублей
или сшивания линий. Исходники сохраняются, а происхождение каждой линии
записано в отчёте. `--resume` проверяет точные входы и результаты. Это
черновая автоматическая оцифровка, а не научно подтверждённая финальная карта.

**Проверка наложения на геофизические профили без редактирования (0.3.7):** отдельный модуль `python -m gravdigitizer.profile_review` (команда и обязательные SHA-256 указаны выше) ищет длинную почти прямую линию с регулярными компактными точками наблюдений. В JSON отмечает только протяжённые участки кандидатов, совпадающие с подтверждённым участком профильной линии по положению и направлению; дублирующие интервалы объединяются без двойного подсчёта длины. Нужны неизменённый автоматически полученный GeoPackage и его точный отчёт, исходный растр без ресэмплинга/ректификации, воспроизводимая метрическая привязка. При внешних опорных точках явно задайте исходный файл и его проверенный SHA-256. Модуль не удаляет объекты, не обрезает и не перестраивает линии, не меняет `Z_mGal` и не использует ручной эталон. Он может обнаружить лишь часть профильного штриха и пропустить другие смешанные линии: отсутствие отметки не доказывает правильность объекта. Это список участков для проверки, а не научно подтверждённое исправление карты.

**Автоматическое черновое заполнение значений (экспериментальный режим 0.3.6):** отдельный модуль `python -m gravdigitizer.auto_values` (полная команда выше) не меняет режим `digitize` по умолчанию. Включайте его только при явно подтверждённой владельцем калибровке именно этой серии: ненулевые значения отрицательные, десятые доли мГал, шаг 0,5 мГал, настоящий ноль остаётся нулём. Положительный явный знак, конфликт показаний, ненадёжная принадлежность подписи, неоднозначная геометрия или устаревшие исходники приводят к отказу от присвоения. Нужен неизменённый исходный комплект GeoPackage/JSON/CSV/маски и растра без ресэмплинга/ректификации, с независимо подтверждённой метрической привязкой. Программа автоматически записывает только строгие черновые значения методом `auto_ocr_draft`; в JSON различаются подтверждение независимым локальным OCR и более слабый однодвижковый вариант. Не использует ручной эталон при распознавании, не объединяет линии и не достраивает неизвестные значения. Геометрия и Id не меняются, исходные файлы сохраняются. Результат может не содержать ни одного присвоенного значения и не является проверенной научной картой.

**Проверка знака и соседних изоаномалий без редактирования:** экспериментальный модуль запускается отдельно на неизменённых GeoPackage, исходном JSON-отчёте и таблице OCR без утверждённых значений:

```text
python -m gravdigitizer.neighbor_values --report sheet.report.json --main sheet.gpkg --review sheet.review.gpkg --values-csv sheet.values_review.csv --unmasked sheet.unmasked.gpkg --output sheet.neighbors.json --unsigned-sign=-1 --decimal-places=1 --step=0.5
```

Такая калибровка допустима только для серии карт, где владелец подтвердил отрицательные ненулевые аномалии, десятые доли мГал и шаг 0,5 мГал. Например, распознанное `350` означает кандидат `−35,0 мГал`; нулевое значение остаётся нулём. Положительная явная подпись, противоречащая этой калибровке, конфликтующие числовые показания, неоднозначное владение текстовым разрывом и противоречивый знак в отчёте не исправляются молча. Другой серии нужна своя калибровка.

Программа проверяет точные отпечатки трёх слоёв, принадлежность строки OCR кандидату и области подписи, исходные файлы до и после проверки; дополнительно можно указать известный SHA-256 отчёта через `--expected-report-sha256`. Требуется общая метрическая проекция (не Web Mercator). Соседство ищется по встречным нормальным сечениям, совпадению локальных участков и касательных; промежуточные кандидаты, включая слой проверки, остаются препятствиями. Отсутствие пересечённой линии в оцифрованном слое не доказывает отсутствия пропущенной изоаномали на скане. Поэтому JSON показывает только геометрическое соседство, согласованные/конфликтующие кандидаты и неопределённость. Равные уровни возможны у перегиба поля; отличие на 0,5 мГал не доказывает, что между линиями нет потери геометрии. На одном тестовом листе найдено две пары с согласованным шагом среди 12 предварительных подписанных кандидатов. Это не гарантия точности всей карты. Модуль не использует ручной эталон при проверке, не меняет геометрию, `Z_mGal` и исходные файлы, не заполняет неизвестные модули и не формирует файл утверждения.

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

For a **standalone, review-only** higher-recall search, without contour extraction:

```text
gravdigitizer ocr-review maps/sheet.tif --output output/expanded.anchors.csv --max-groups 500 --label-step 0.5 --implicit-decimal-places 1
gravdigitizer review maps/sheet.tif --max-dimension 0 --output output/expanded.html --anchors output/expanded.anchors.csv
```

Use the label-step and decimal settings only when independently verified for your sheet. Unsigned readings always stay sign-unknown in this command. It accepts a native half-open `--roi`, explicit label-range/step/scale/decimal settings, and `--max-groups` from 1 to 1000 (default 200). It does not resample or rectify the raster, trace vectors, create masks, write Z, or modify `digitize`. Output paths must be fresh. CSV includes a companion `.csv.review.json` with source and pixel fingerprints, settings and all proposals; keep both together, or use a self-contained `.json` output. The offline review refuses a mismatched or resampled source and requires explicit approval; raw files cannot be loaded with `--labels`. Larger budgets can find more labels **and** false readings; this is not contour-association evidence.

A local development comparison of 20 manually centered/oriented historical label crops yielded 19/20 correct RapidOCR recognitions, versus 6/20 with Tesseract. This was an **isolated recognition test**, not full-sheet candidate detection or end-to-end contour/value validation, and should not be extrapolated to arbitrary maps or used to estimate final vector accuracy. Candidate grouping/localization and sign association still require review. The optional CI smoke tests installation/imports without running the model; actual Windows ONNX inference has not been verified by this Linux development run.
