# Manuscript to artifact map

Paths below are relative to the repository. Running `python reproduce.py` writes `reproduced/tables/` and `reproduced/figures/`.

| Manuscript item | What to open or run |
| --- | --- |
| Tables 1, 3 and 4 | `reference/descriptive-tables.tex` contains the original related-work, experimental-design and estimator-settings tables. Cited entries are in `reference/descriptive-references.bib`. |
| Table 2 | `table_02_cohort.csv` combines the audited cohort counts with the observed number of configurations per target. |
| Table 5 and Figure 2 | `table_05_local_learning.csv`, `results/primary/main_project_metrics.csv` and `main_local_learning.csv`. Improvement is the median of paired project differences. |
| Table 6 and Figures 3–5 | `table_06_aggregate.csv` and `results/primary/main_inference.csv`. The additional RQ2 CSVs report MAE–MdAE sign agreement, changes after omitting one project and agreement between the two datasets. Figure 3 uses estimates. Figures 4 and 5 show simultaneous intervals for all-source and fixed-source mixed training. |
| Figure 6 | `results/primary/main_adjusted_project_summary.csv`. Intervals for project summaries are Bonferroni-adjusted within dataset and metric. |
| Figure 7 | `results/primary/main_project_transfer_gains.csv`. The heat map summarizes 20 mixed conditions per project and estimator. |
| Table 7 and Figure 8 | `table_07_boundaries.csv`, `rq3_projectwide_crossovers.csv` and the project-wide rows of `main_inference.csv`. Both source budgets yield the same relative crossover for Median on TAWOS project 28 under MIX. |
| Table 8 and the GPT2SP supplement | `table_08_matched_estimators.csv` and `gpt2sp_supported_conditions.csv`. The latter lists the four absolute and six relative supported aggregate envelope conditions with their bounds. Direct estimator contrasts are in `results/matched/gpt2sp_paired_gain_contrasts.csv`. |
| Figure 9 | `results/primary/main_compatibility.csv` and `rq4_correlations.csv`. Spearman correlations and leave-one-project-out ranges are recalculated from project summaries. |
| Figure 10 | `results/sensitivity/seed_ranges.csv` contains the 1,080 condition-level ranges from seeds 42, 43 and 44 for BERT, SPERT and Deep-SE. `analysis/seed_ranges.py` documents how to reconstruct the table given authorized Deep-SE predictions. |
| Figure 11 | `results/temporal/recent_revalidation_summary.csv` and `rolling_revalidation_summary.csv`. The plotted columns contain aligned absolute gains and simultaneous interval endpoints. |
| Other sensitivity analyses | `results/primary/main_margin_*.csv`, `results/sensitivity/06D2D_*.csv`, `results/temporal/` and `results/repeatability/`. See the matching protocol for estimator coverage. The detection analysis pertains to the earlier six-estimator study. |

## Figure files

`figures/index.csv` maps manuscript figure and part numbers to the exact PDF filenames and SHA-256 hashes. Figures 4 and 5 each use two files. Figure 1 is a drawn workflow. Edit `figures/F1_overall_research_workflow.drawio` in diagrams.net or use the supplied PDF.

The local program replots Figures 2–11 from the released numbers. The original Colab sources and revised plotting cells are in `workflow/figures/`. For Figures 2, 3, 6 and 7 the local renderer reconstructs the manuscript panels from the archived tables. Typography, panel layout and PDF metadata can differ between renderers. Use the checked-in PDFs for the submission artwork.
