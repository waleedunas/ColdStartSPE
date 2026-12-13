# ColdStartSPE

Replication materials for *Characterizing Cross-Project Transfer Boundaries in Automated Story Point Estimation*, by Waleed Younas, Jing Zhao and Tahreem Iqbal. Version 1.0.0.

The study measures what adding external project data contributes to story point estimates as a target team accumulates 10, 25, 50, 100 or 200 local labels. The primary analysis covers seven estimators on 12 TAWOS and six NeoDataset target projects. The separate GPT2SP comparison matches eight estimators on six TAWOS projects.

## Reproduce the paper on a CPU

Extract the release and open a terminal in the folder containing `reproduce.py`. The tested environment used Python 3.12.16. On Windows, activate the virtual environment with `.venv\Scripts\activate` in Command Prompt.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The command verifies file checksums, reconstructs the five numerical manuscript tables and writes the 11 figures as 13 PDFs in `reproduced/`. The checked-in `figures/` directory contains the manuscript artwork. Figure 1 also has an editable diagrams.net source. The other ten figures are plotted from numerical results. The [artifact map](docs/artifact-map.md) identifies their inputs and explains differences in rendering.

For a browser-only run, open `Reproduce_in_Colab.ipynb` in Google Colab, choose **Run all** and select the GitHub release ZIP when prompted. The final cell starts a browser download of one ZIP containing the tables and figures. The same ZIP remains available in Colab's Files panel.

## Recompute the uncertainty estimates

Extract both Zenodo ZIPs into the same parent directory. They share a single `ColdStartSPE/` folder. From that folder, run the following command in the environment above.

```sh
python reproduce.py --bootstrap all
```

This additionally rebuilds the primary and matched intervals from the original 10,000 bootstrap repetitions. It checks 23,520 condition-level rows and 4,704 curve classifications against the frozen files. See [bootstrap files and methods](docs/bootstrap.md) for partial runs, units and validation tolerances.

## Find a result

| Location | Contents |
| --- | --- |
| `results/primary/` | Seven-estimator project metrics, transfer gains, intervals, classifications, boundary and margin analyses |
| `results/matched/` | Eight-estimator six-project supplement, including paired GPT2SP contrasts |
| `results/design/`, `results/temporal/`, `results/sensitivity/`, `results/repeatability/` | Cohort counts, temporal designs, seed ranges, conditional detection and original cross-environment checks |
| `reference/`, `figures/` | Descriptive manuscript tables, their bibliography and final figure files |
| `analysis/` | Portable Python code for tables, figures and interval reconstruction |
| `workflow/`, `protocols/` | Original scientific notebooks, training and statistical scripts, frozen run settings and file fingerprints |

The public analysis starts with project-level results. Rebuilding the experiments from issue text requires the audited input records, embeddings, issue-linked predictions and chronological split files. The [data and training guide](docs/data-and-training.md) identifies the sources, checksums and limits on reconstructing the historical snapshot.

## Credit and reuse

Use `CITATION.cff` to cite this release. The study authors license their code under MIT and their original figures and aggregate results under CC BY 4.0. See [license scope and attribution](LICENSES.md).
