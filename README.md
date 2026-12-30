# Forest of Evolutionary Hierarchical Classifiers (FEHC)

FEHC tackles multiclass classification when class frequencies are uneven. A genetic search selects the hierarchy, features, and candidate classifier for each hierarchical model. Stratified underbagging addresses class imbalance, and the forest combines the models' predictions.

**Paper** · [To Combat Multiclass Imbalanced Problems by Aggregating Evolutionary Hierarchical Classifiers](https://doi.org/10.1109/TNNLS.2024.3383672) · *IEEE Transactions on Neural Networks and Learning Systems*, 2025

## Installation

Install directly from GitHub.

```bash
python -m pip install "git+https://github.com/CUHKSZ-NING/FEHCClassifier.git"
```

For a local checkout, run this command from the repository root.

```bash
python -m pip install '.'
```

## Quickstart

```python
import random

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from fehc import FEHCClassifier

random.seed(7)
np.random.seed(7)

X, y = make_classification(
    n_samples=240, n_features=8, n_informative=5,
    n_classes=3, n_clusters_per_class=1, weights=[0.65, 0.23, 0.12],
    random_state=7,
)
X_train, X_test, y_train, _ = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=7,
)
model = FEHCClassifier(n_estimators=2, population=4, iteration=2, verbose=False)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)
print(predictions.shape, probabilities.shape)
```

Existing scripts can still use `from FEHCClassifier import FEHCClassifier`.

## Inputs and outputs

- `X` is a dense numeric array. `y` is a one-dimensional array of consecutive integer labels from `0` to `n_classes - 1`.
- `predict(X)` returns class labels. `predict_proba(X)` has one column per class, in integer-label order.
- `base_estimators` is an optional dictionary of candidate classifiers with `predict_proba`. `n_estimators`, `population`, and `iteration` control the forest size and genetic search. Pass `n_test_estimators=1` to `predict` or `predict_proba` to use a single hierarchical classifier.

## Reproducing the paper

See the repository's [Releases](https://github.com/CUHKSZ-NING/FEHCClassifier/releases) for the benchmark data listed in the original README. The paper describes the multiclass evaluation protocol and the full search settings.

## Citation

```bibtex
@article{ning2025fehc,
  title = {To Combat Multiclass Imbalanced Problems by Aggregating Evolutionary Hierarchical Classifiers},
  author = {Ning, Zhihan and Jiang, Zhixing and Zhang, David},
  journal = {IEEE Transactions on Neural Networks and Learning Systems},
  year = {2025},
  volume = {36},
  number = {3},
  pages = {5258--5272},
  doi = {10.1109/TNNLS.2024.3383672}
}
```
