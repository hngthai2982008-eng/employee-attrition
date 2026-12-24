# What can a 10% review budget actually find?

**Original · CC0 synthetic data only.** The experiment asks whether a tree model earns its complexity and how a fixed budget changes the interpretation of a ranking score. No real staff or employment decisions are involved.

## A comparison with one reserved test

The original file contained 5,000 unique IDs. The audit found no missing values, constants, repeated profiles or one-field neighbors. On the 4,000 development rows, the strongest single-feature rank AUC was 0.7218 for burnout. The ID scored 0.5057. No field reached the 0.90 review threshold. The check cannot establish whether the scores would have been available at prediction time.

A stratified split reserved 1,000 rows before fitting. Five shared development folds let each comparison use the same observations. The experiment fixed the candidates in advance and favored logistic regression unless the entire approximate paired interval supported trees.

![Original CC0 synthetic data. Logistic leads all five folds. The paired interval includes zero.](figures/original-folds.png)

Logistic regression averaged **0.7660** ROC AUC across folds, with a sample SD of 0.0254. Trees averaged **0.7570**, SD 0.0232. The paired tree difference was −0.0090 with an approximate 95% interval from −0.0213 to +0.0033. This experiment did not show an advantage for trees. The interval still allows a small gain for trees, so the evaluation leaves the ordering uncertain. Prefer logistic regression for its simplicity.

## Ranking and errors tell different stories

On pooled out-of-fold predictions, the top 400 scores included 209 positives and 191 false alarms. The other 3,600 rows contained 507 missed positives. Among selected rows, the median predicted probability was 56.5% for true positives and 50.7% for false positives. The 68 predictions above 70% averaged 79.6%, while 64.7% were positive. This small high-score tail suggests overconfidence.

![Original CC0 synthetic data. A 10% review budget captures 29% of positives. High-score bins fall below perfect calibration.](figures/original-errors.png)

The single final check used the full logistic pipeline. On the 1,000 reserved rows its ROC AUC was **0.7781** and Brier score was **0.1244**. The top 100 contained 54 true positives and 46 false positives. The other rows contained 125 missed positives. Precision was 54.0% and recall was 30.2%. The budget missed most positive labels despite useful ranking.

## Patterns in a generator

**These relationships describe the synthetic generator. They cannot explain human behavior or guide decisions about individuals.** On validation folds, shuffling burnout reduced mean AUC by 0.0288, manager support by 0.0252 and engagement by 0.0189. Mean logistic weights per training standard deviation were respectively +0.358, −0.375 and −0.316. For each weight, the dot shows the mean and the bar spans the minimum and maximum across five overlapping training fits. These ranges describe observed variation across folds. Correlation between features affects both measures.

![Original CC0 synthetic data. Burnout, manager support and engagement have the largest numerical permutation drops.](figures/original-drivers.png)

Removing age, gender and marital status shifted mean logistic AUC by +0.0018, with an approximate interval from −0.0030 to +0.0066. Similar overall performance masks small subgroup counts. Among 77 synthetic rows labelled non-binary, there were only nine positives. At the global cutoff the full model found zero and the reduced model found two. One additional match changes subgroup recall by 11.1 percentage points. Neither estimate establishes fairness.

The [executed notebook](../notebooks/employee_attrition.ipynb) includes every fold, group and calibration bin. A future validation design would require documented feature timestamps, an explicit horizon and a later evaluation cohort. The present evidence supports a synthetic benchmark only.
