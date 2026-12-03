# k-Nearest Neighbors in C

A C11 implementation of k-nearest neighbors built around two callbacks, one for distance and one for class labels. The same classifier handles different record types. The benchmark exercises that interface on three binary classification datasets.

## Run locally

You need a C11 compiler and Make. Downloading benchmark data also requires `curl`, `unzip`, and either `sha256sum` or `shasum`.

```sh
make test       # unit tests, with no external data required
make sanitize   # AddressSanitizer and UndefinedBehaviorSanitizer
make data       # download and verify the benchmark CSV files
make benchmark  # run the benchmark on all three datasets
```

## Benchmark results

The table uses the same `k = 5` for all three datasets. Values are the mean ± sample standard deviation over ten stratified splits, with roughly 75% of each class for training and 25% for testing. The benchmark uses seeds 1 through 10 and a common grid of `k = 1, 3, 5, 7, 9`.

| Dataset | Rows | Positive class | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Pokémon | 800 | 8.1% | 0.948 ± 0.011 | 0.739 ± 0.129 | 0.581 ± 0.129 | 0.638 ± 0.081 |
| Speed Dating | 8,378 | 16.5% | 0.837 ± 0.007 | 0.512 ± 0.042 | 0.256 ± 0.024 | 0.341 ± 0.026 |
| Student Performance | 395 | 67.1% | 0.672 ± 0.040 | 0.712 ± 0.025 | 0.862 ± 0.036 | 0.780 ± 0.027 |

At `k = 5`, Speed Dating accuracy is near the 83.5% majority-class baseline and the model finds about one quarter of actual matches. For Student Performance, the same setting is near the 67.3% majority-class accuracy on the test splits. Splits are by row, so results do not estimate generalization to entirely new participants or Pokémon families.

All five values of `k`, train/test sizes, and measured CPU times are recorded in [the benchmark report](BENCHMARK.md).

## Implementation

- `predictKnn` walks a singly linked list and keeps the `k` closest records in a sorted buffer. It predicts by majority vote and breaks a vote tie using the closest neighbor among the tied classes.
- The loader owns each record. Training and test lists borrow pointers, and preprocessing stores transformed features alongside the original values.
- Each split fits its medians and z-score statistics on the training rows, then applies the same transform to both splits. Speed Dating uses median imputation. Its features exclude both participants' decisions, and Student Performance excludes prior period grades.
- Tests cover list operations, predictions and ties, stratified split reproducibility, metrics, and CSV preprocessing. [The GitHub Actions workflow](.github/workflows/ci.yml) runs the tests and sanitizers on Ubuntu and macOS.

## Datasets

The download script validates the SHA-256 checksum of each CSV so repeated runs use the same dataset snapshots.

- **Pokémon** predicts the `Legendary` flag from numerical stats. [Original Kaggle dataset](https://www.kaggle.com/datasets/abcsds/pokemon) · [CSV mirror](https://github.com/yangobeil/Pokemon-legendaries/blob/master/Pokemon.csv)
- **Speed Dating** predicts reciprocal interest (`match`) using 58 numerical features. The data comes from Ray Fisman and Sheena Iyengar's experiment. [OpenML dataset](https://www.openml.org/d/40536) · [CSV source](https://github.com/datasets/speed-dating)
- **Student Performance** predicts whether the final mathematics grade reaches 10 out of 20. The download uses `student-mat.csv` by Paulo Cortez, distributed under CC BY 4.0. [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320/student%2Bperformance) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
