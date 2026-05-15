# Classification Metrics Report

This report is computed offline from saved prediction files; it does not rerun model inference.

## Metric Rationale

- Accuracy is retained as the primary metric because MMLU-Redux is a single-label multiple-choice task and the OK-filtered test set is reasonably balanced by subject.
- Subject macro accuracy gives each subject equal weight, checking that aggregate accuracy is not driven by larger subjects.
- Macro F1 and balanced accuracy evaluate multiclass answer-label behavior across A/B/C/D without letting common labels dominate.
- Weighted F1 is included as a support-weighted multiclass quality check that remains comparable to the overall data distribution.

## Dataset Subject Balance

Rows: 5330; subjects: 57; min/median/mean/max per subject: 43/97.0/93.51/100; max/min ratio: 2.33.

| Subject | Count | Share |
|---|---:|---:|
| abstract_algebra | 89 | 1.67% |
| anatomy | 99 | 1.86% |
| astronomy | 94 | 1.76% |
| business_ethics | 85 | 1.59% |
| clinical_knowledge | 99 | 1.86% |
| college_biology | 98 | 1.84% |
| college_chemistry | 75 | 1.41% |
| college_computer_science | 97 | 1.82% |
| college_mathematics | 99 | 1.86% |
| college_medicine | 87 | 1.63% |
| college_physics | 100 | 1.88% |
| computer_security | 97 | 1.82% |
| conceptual_physics | 92 | 1.73% |
| econometrics | 97 | 1.82% |
| electrical_engineering | 98 | 1.84% |
| elementary_mathematics | 97 | 1.82% |
| formal_logic | 87 | 1.63% |
| global_facts | 88 | 1.65% |
| high_school_biology | 95 | 1.78% |
| high_school_chemistry | 99 | 1.86% |
| high_school_computer_science | 100 | 1.88% |
| high_school_european_history | 91 | 1.71% |
| high_school_geography | 100 | 1.88% |
| high_school_government_and_politics | 100 | 1.88% |
| high_school_macroeconomics | 97 | 1.82% |
| high_school_mathematics | 100 | 1.88% |
| high_school_microeconomics | 98 | 1.84% |
| high_school_physics | 97 | 1.82% |
| high_school_psychology | 96 | 1.80% |
| high_school_statistics | 98 | 1.84% |
| high_school_us_history | 100 | 1.88% |
| high_school_world_history | 99 | 1.86% |
| human_aging | 87 | 1.63% |
| human_sexuality | 81 | 1.52% |
| international_law | 95 | 1.78% |
| jurisprudence | 99 | 1.86% |
| logical_fallacies | 74 | 1.39% |
| machine_learning | 89 | 1.67% |
| management | 99 | 1.86% |
| marketing | 96 | 1.80% |
| medical_genetics | 100 | 1.88% |
| miscellaneous | 90 | 1.69% |
| moral_disputes | 96 | 1.80% |
| moral_scenarios | 97 | 1.82% |
| nutrition | 97 | 1.82% |
| philosophy | 89 | 1.67% |
| prehistory | 100 | 1.88% |
| professional_accounting | 92 | 1.73% |
| professional_law | 82 | 1.54% |
| professional_medicine | 99 | 1.86% |
| professional_psychology | 96 | 1.80% |
| public_relations | 91 | 1.71% |
| security_studies | 94 | 1.76% |
| sociology | 98 | 1.84% |
| us_foreign_policy | 99 | 1.86% |
| virology | 43 | 0.81% |
| world_religions | 99 | 1.86% |

## Answer Label Balance

| Label | Count | Share |
|---|---:|---:|
| A | 1200 | 22.51% |
| B | 1296 | 24.32% |
| C | 1365 | 25.61% |
| D | 1469 | 27.56% |

## Run-Level Metrics

| Run | Accuracy | Subject Macro Acc. | Macro F1 | Weighted F1 | Balanced Acc. | Parse Rate | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|
| mmlu_redux_ok_no_tools_gpt_4p1mini/debate | 87.49% | 87.47% | 87.46% | 87.54% | 87.49% | 99.91% | 5 |
| mmlu_redux_ok_no_tools_gpt_4p1mini/least_to_most | 88.84% | 88.75% | 88.82% | 88.89% | 88.83% | 99.91% | 5 |
| mmlu_redux_ok_no_tools_gpt_4p1mini/self_consistency | 83.96% | 83.95% | 84.03% | 84.11% | 83.94% | 99.66% | 18 |
| mmlu_redux_ok_no_tools_gpt_4p1mini/zero_shot | 84.03% | 84.01% | 84.19% | 84.26% | 84.04% | 99.49% | 27 |
| mmlu_redux_ok_tools_gpt_4p1mini/debate | 84.37% | 84.30% | 84.32% | 84.39% | 84.41% | 100.00% | 0 |
| mmlu_redux_ok_tools_gpt_4p1mini/least_to_most | 85.31% | 85.28% | 85.27% | 85.31% | 85.35% | 100.00% | 0 |
| mmlu_redux_ok_tools_gpt_4p1mini/self_consistency | 84.56% | 84.53% | 84.48% | 84.56% | 84.56% | 100.00% | 0 |
| mmlu_redux_ok_tools_gpt_4p1mini/zero_shot | 84.41% | 84.40% | 84.31% | 84.41% | 84.40% | 100.00% | 0 |

