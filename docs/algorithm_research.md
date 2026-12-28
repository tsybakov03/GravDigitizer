# Algorithm research: raster contour recovery

The core problem is **semantic centreline extraction**, not just vectorization:
a printed line can denote gravity, hydrography, a surveying profile, a grid,
text or something else. Geometry alone cannot always distinguish them.
For a legacy monochrome scan, a plausible contour is not evidence that it is
a genuine gravity contour, and an unrecognized label is not a numeric zero.

## Primary sources and transferable ideas

| Source | Relevant idea | Limit in GravDigitizer |
|---|---|---|
| [GeoMagPro geophysical-map workflow](https://doi.org/10.26650/ijeggeo.1910698) / [source repository](https://github.com/edmadz/MapDigitizer-Module) | Numeric OCR and local spacing, then coherent field construction | Colour-separated scanned maps and manually labelled examples are not equivalent to monochrome overlapping linework. Do not copy unverified code or substitute synthetic GCPs/values. |
| [TGGLinesPlus paper](https://arxiv.org/abs/2403.18038) / [repository](https://github.com/GeoAIR-lab/TGGLinesPlus) | Skeleton graphs, endpoint and junction handling | Generic centreline algorithms improve line topology, not semantic identification. |
| [Skan documentation](https://skeleton-analysis.org/stable/api/skan.csr.html) | Sparse graph analysis and branch measurements | Helpful representation, not a trained classifier. |
| [R2V contour workflow](https://r2v.ablesw.com/contour.html) / [manual](https://www.ablesw.com/r2v/R2Vmanual.pdf#page=66) | Cross a contour series with a line and specify the interval | Independent verified anchors, full crossing inventory, monotonicity and abstention are necessary for the gravity use case. |
| [GeoTrace](https://github.com/lachlangrose/GeoTrace), [ArchaeoTrace](https://plugins.qgis.org/plugins/ai_vectorizer/) and [Hamiltonian Fast Marching](https://www.ipol.im/pub/art/2019/227/) | Assisted directional least-cost path between control points | A visually plausible path can follow a wrong branch; requires false-connection testing. |
| [GRASS r.thin](https://grass.osgeo.org/grass-stable/manuals/r.thin.html) | Raster skeletonization and cleanup | Thinning and vectorization alone cannot remove semantic nuisance lines. |
| [MapKurator](https://arxiv.org/abs/2306.17059) | Map-specific text spotting | Text localization is separate from signed numeric recognition and contour association. |

These are independently researched **concepts**, not borrowed source code.
The implementation is original and MIT; no third-party GPL or proprietary
implementation is incorporated.

## Development decisions for v0.4.2

- Curved contour family relationships are promising as a diagnostic, but a
  successful synthetic family test does not establish discrimination between
  gravity, rivers and surveying lines. No automatic class change.
- Directional endpoint routing failed its predeclared synthetic quality gate
  (33/60 correct recoveries and one false connection). Do not enable it as a
  production gap-joining method.
- Numeric transect preview passed 46 frozen synthetic cases. The new
  assisted mode uses exact pixel-centre intersections, signed half-step
  arithmetic, full-source binding and explicit operator attestations. No Z is
  applied or verified solely by the numerical calculation.
- Optional rejection categories collect **whole-candidate** feedback
  separately from vectors and automatic outputs. This is not pixel truth,
  independent scientific certification, or automatic training data.
  Ambiguous labels stay excluded; concrete labels still require validation.

Further improvements require independent positive and nuisance examples,
preferably covering the same scanning conventions and real hydrographic
and text intersections. Evaluate precision and recall with independent
held-out data and false-join tests before replacing any automatic output.
