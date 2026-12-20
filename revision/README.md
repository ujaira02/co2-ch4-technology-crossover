# Revision analyses (SPT major revision)

Scripts that answer the reviewers on top of a completed v1.6.0 baseline run. Run them from the
repository root in this order; each writes under `revision/results/` unless `--out` says otherwise.

| Step | Script | Reviewer comments | Needs |
|---|---|---|---|
| 1 | `revision/scripts/sensitivity.py --cases base` | all | baseline `results_P08` |
| 2 | `revision/scripts/revision_checks.py` | R1.6, R1.7, R1.8, R1.12, R2.3, R3.6 | baseline, raw membrane files |
| 3 | `revision/scripts/eos_check.py` | R3.5 | scenario grid; CoolProp optional |
| 4 | `revision/scripts/sensitivity.py --cases all` | R1.1-R1.3, R1.9, R1.11, R3.3, R3.4 | step 1 passed |
| 5 | `revision/scripts/redraw_si_figures.py` | R1.13, R1.15 | `source_data/` only |
| 6 | `revision/scripts/write_tex.py` | all | results of steps 1-5 |
| 7 | `revision/scripts/apply_tex_edits.py --tex-dir <manuscript folder>` | all | step 6 |

`sensitivity.py --cases list` prints the predeclared cases. The base case recomputes the archived
atlas with the maintained pipeline and stops the run if any winner or cost differs. Per-case atlases
are written to `revision/results/sensitivity/cases/` and are not committed; the summaries are.
Trial ranges are engineering sensitivity grids for discussion, not validated material properties.
