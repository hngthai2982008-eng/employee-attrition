# Data provenance and boundaries

## Original · source of every saved measurement

[Employee Attrition & HR Analytics 2026 by uditjain13](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026) is listed as CC0. The author describes a NumPy simulation with no real employees. The input used here is the public archive available on 24 December 2026. Its exact version is identified by content because the archive does not carry a verified version number.

| Original · CC0 file | SHA-256 |
| --- | --- |
| `archive.zip` | `b17ca3312c9cb9d65dec9cc6c5e403cccd835bf38610950c0350ba53563dc11e` |
| `employee_attrition_hr_2026.csv` | `46f96a32f09160995ab8e48e990f0d4716b9a00591d8092d1eff42fa2cf7b293` |

The package omits both files. Place the archive in `data/raw/original-cc0/`. The loader starts Python in isolated mode, checks the archive before reading it and accepts a single fixed CSV name and size. It creates a dedicated `extracted/` folder and writes a new CSV only into an empty folder. It checks the CSV on every read. A repackaged archive can fail even if its rows have not changed. Preserve the pinned copy or review the new release separately before changing either hash.

### Original · schema and leakage review

There are 5,000 rows, 29 columns and 895 positive labels. Each row represents one synthetic profile. There is no verified time origin, observation horizon, currency definition or outcome timestamp.

| Original · field family | Treatment |
| --- | --- |
| `attrition` | Binary outcome. Yes = 1, No = 0. |
| `employee_id` | Identity and group audit only. The numeric order also receives a single-feature screen. |
| `age`, `gender`, `marital_status` | Sensitive. Report age bands below 30, 30–44 and 45+, plus the supplied categories. Repeat both learned candidates without these three fields. |
| Education, department, role, work mode, AI use | Nominal inputs. Fold-local mode imputation and encoding. |
| Pay, experience, hours, travel, scores and ratings | Numerical inputs, including ordered levels. Median imputation inside each fit. Logistic regression also scales these inputs. |

[The schema contract](../src/attrition/schema.py) lists every reviewed name. All other fields are excluded. Explicit examples include exit dates, termination reasons and exit interviews. For a newly identified post-outcome input, pass its name in `audit.split(df, post_outcome=("last_review_score",))` before fitting. Review timing matters even for allowed names such as burnout and engagement. No field in the pinned input is documented here as measured after exit. That uncertainty limits the experiment to cross-sectional prediction.

Repeated employee IDs and duplicate profiles form connected groups. With at least three eligible fields, the audit also links profiles differing in exactly one field. The profile key uses reviewed, non-sensitive predictors so both model variants keep the same separation. Matches require exact equality after schema conversion, including conversion of numeric predictors to float32. Missing values match each other within a field, and `0.0` equals `-0.0`. The audit compares codes for the fields before and after each omitted field. Each pair uniquely identifies those values. Links propagate through chains. If all rows form one group, the split stops. Other kinds of disguised repeats can still escape this screen.

## Competition · separate, private and unmeasured

The following is a snapshot of the public information checked by the project lead on **24 December 2026**. Rules and dates may change. The owner has not joined. This project never signs in or fetches competition data.

- [Predicting Employee Attrition · Playground Series Season 6 Episode 12](https://www.kaggle.com/competitions/playground-series-s6e12) opened 1 December 2026. The stated entry and final submission deadline is 31 December 2026 at 23:59 UTC.
- [Evaluation](https://www.kaggle.com/competitions/playground-series-s6e12/overview/evaluation) uses ROC AUC between the observed target and the predicted probability of `attrition`. The header is `id,attrition` with one probability per test ID. The example starts at 699689. Validation reads actual ordered IDs instead of assuming a starting number.
- [Rules](https://www.kaggle.com/competitions/playground-series-s6e12/rules) describe teams of at most three, five submissions per day, two final selections and no points or medals. Public, reasonably accessible external data is allowed. This analysis never mixes the two sources.
- [Competition data](https://www.kaggle.com/competitions/playground-series-s6e12/data) credits the CC0 dataset above as inspiration and lists CC BY 4.0 for the competition files. Competition rules also prohibit sharing those data with anyone who has not accepted them. Keep files, predictions and executed competition notebooks private.

If permitted files become available, use a private notebook copy, clear its outputs, set `SOURCE = "competition"` and restart from the top. The loader expects `train.csv`, `test.csv` and `sample_submission.csv` under `data/raw/competition/` or the mounted `/kaggle/input/playground-series-s6e12`. Keep the package available from the project or notebook directory. The switch does not install code on Kaggle. Train/test headers must agree except for the target. The loader records input hashes, checks ID and exact predictor overlap and validates sample probabilities and order against test IDs. The local checker accepts plain ASCII decimals from 0 to 1, with a single digit before the optional decimal point and at least one digit after it when present. No official hashes are available for comparison. The local split still reserves part of the labelled training file. No prediction file is generated.

Memory precautions include float32 inputs, categorical storage, bounded vocabularies, sparse one-hot design for logistic, compact ordinal codes for native tree categories and one fit at a time. The test frame is released before fitting. Permutation evaluation uses at most 2,000 validation rows per fold. Real file layout, group sizes, resource use at roughly 700,000 rows and any Kaggle execution remain untested. Recheck the timing and schema before interpreting any new file. Only small, explicitly synthetic fixtures exercise this mode in local tests.
