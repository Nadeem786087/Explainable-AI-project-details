# Breast tumour classification using tabular measurements

The Wisconsin Diagnostic Breast Cancer dataset contains 569 observations with 30 numerical features. The original neural network gates 32 hidden units. Its attention weights cannot be mapped directly to 30 input features. The revised notebook uses separate validation data for callbacks and repeated feature permutation for exploratory interpretation.

Run `python benchmark.py` for a separate logistic regression baseline. Five-fold tuning used 455 observations. On 114 held-out observations it classified 38 of 42 malignant cases and 71 of 72 benign cases correctly. The malignant class is positive in the benchmark. The notebook retains scikit-learn’s original coding, where malignant is 0. The benchmark ROC AUC was 0.995 and balanced accuracy was 0.945. These figures belong only to this split and baseline.

Correlated measurements can share predictive information. Permutation rankings do not identify causes. This exercise has no external clinical validation. The rerun of the attention network classified 110/114 correctly (96.49%), including 40/42 malignant observations. The internal validation partition controlled callbacks. These results come from one split of a previously explored dataset. The small difference from logistic regression does not establish superiority.

## Reproduce the analysis

Use Python 3.12 and run `python -m pip install -r requirements-checks.txt` before the benchmark. See [the recorded output](check.txt). To run [breast_cancer.ipynb](breast_cancer.ipynb), add Jupyter, TensorFlow, seaborn and matplotlib. Run all cells in order with a fresh kernel. The original notebook used test data during model selection. No new neural performance is claimed.

Use requirements-neural.txt in a fresh Python 3.12 environment for the notebook. Neural runs can vary by platform. Code and documentation revised with AI assistance.
