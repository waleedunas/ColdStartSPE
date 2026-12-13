# Bootstrap files and interval checks

The primary archive on Zenodo contains the full software release and the two seven-estimator draw files. The companion archive adds the six-project matched draw file. Extract both in the same parent directory. If you already have the repository, you can instead put the three NPZ files in its `bootstrap/` folder. Each file is checked against its original frozen protocol before use.

| File under `bootstrap/` | Projects | Estimators | Original bytes |
| --- | ---: | ---: | ---: |
| `TAWOS_bootstrap.npz` | 12 | 7 | 259,572,080 |
| `NEO_bootstrap.npz` | 6 | 7 | 144,652,168 |
| `matched_bootstrap_draws.npz` | 6 TAWOS | 8 | 174,117,317 |

```sh
python reproduce.py --bootstrap primary
python reproduce.py --bootstrap matched
python reproduce.py --bootstrap all
```

Use `--bank-dir /path/to/draws` if the files are elsewhere. `--output /path/to/output` changes the destination. With no options, the software uses the small CSVs bundled with the repository. `python reproduce.py --verify-only` uses only the Python standard library.

The study used paired, hierarchical project and test-issue resampling with 10,000 repetitions and seed 42. The files preserve draw-level estimates used for inference. Neural results use mean absolute error across seeds per issue before project-level aggregation. The replay takes percentiles or maxima of deviations over the same family of comparisons as the original analysis. Column `method` identifies pointwise, within-curve simultaneous, aggregate envelope or project-wide inference. Bounds are evaluated against ±5 percentage points for relative gain or ±0.10 story points for absolute gain. Paired estimator contrasts use zero.

All three files can be read with NumPy using `allow_pickle=False`. They contain numerical estimates, draw indices and labels for the projects, models, metrics and design conditions. Project identifiers are the identifiers used in the manuscript. The original identifiers and text of individual issues are outside the release.

## Validation

The program joins regenerated and archived records by their scientific keys and checks each bound, estimate, label and classification. Numeric comparisons use an absolute tolerance of 1e−9 and a relative tolerance of 1e−10. Categorical values and missing-value positions must agree. Regenerated CSVs can differ in row order or decimal formatting.

| Output checked from the draws | Primary rows | Matched rows |
| --- | ---: | ---: |
| Condition-level inference | 16,800 | 6,720 |
| Curve classifications | 3,360 | 1,344 |
| Adjusted project summaries | 36 | — |
| Local-learning estimates | 70 | — |
| Differences between the 200- and 10-label gains | 112 | — |
| GPT2SP paired contrasts | — | 280 |

The matched contrasts compare GPT2SP with each of seven comparators. The adjustment covers 140 contrasts within each gain metric. Both sets of 140 intervals include zero. Archive hashes for the NPZ files are listed in `bootstrap/SHA256SUMS`. Exact original input and output hashes also appear in `protocols/primary.json` and `protocols/matched.json`.

The root `SHA256SUMS` covers the immutable scientific files. The overview README and `CITATION.cff` can be updated with the public repository and DOI when the release is published.
