from pathlib import Path
import openml
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

# OpenML AutoML Benchmark Classification Suite (Suite 271) subset
TASK_IDS: list[int] = [
    359955,  # blood-transfusion-service-center
    359956,  # qsar-biodeg
    359958,  # pc4
    359959,  # cmc
    359960,  # car
    359962,  # kc1
    359965,  # kr-vs-kp
    359968,  # churn
]

RANDOM_STATE: int = 42
N_SPLITS: int = 5
OUTPUT_DIR: Path = Path("outputs")


def ensure_output_dir(output_dir: Path = OUTPUT_DIR) -> Path:
    """Create the outputs directory if it does not already exist."""
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def load_openml_task_data(
    task_id: int,
) -> tuple[pd.DataFrame, "pd.Series", list[str], list[str], int, str]:
    """
    Fetch an OpenML task without downloading legacy datasplits.arff files.

    Returns:
        X: Features DataFrame with string column names.
        y_enc: Integer-encoded target array/series starting at 0.
        num_cols: List of non-categorical feature column names.
        cat_cols: List of categorical feature column names.
        n_classes: Number of unique target classes.
        dataset_name: Name of the underlying OpenML dataset.
    """
    # download_splits=False avoids broken ARFF split files on OpenML
    task = openml.tasks.get_task(task_id, download_splits=False)
    dataset = task.get_dataset()

    X, y, categorical_indicator, _ = dataset.get_data(
        target=task.target_name,
        dataset_format="dataframe",
    )

    X = X.copy()
    X.columns = [str(col) for col in X.columns]

    cat_cols = [
        col for col, is_cat in zip(X.columns, categorical_indicator) if bool(is_cat)
    ]
    num_cols = [col for col in X.columns if col not in cat_cols]

    y_enc = LabelEncoder().fit_transform(y)
    n_classes = int(pd.Series(y_enc).nunique())

    return X, y_enc, num_cols, cat_cols, n_classes, str(dataset.name)


def get_cv_splitter(
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> StratifiedKFold:
    """Return a consistent stratified k-fold cross-validator across all models."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def evaluate_probabilities(
    y_true,
    y_prob,
    n_classes: int,
) -> tuple[float, float]:
    """
    Compute (roc_auc, log_loss) for binary or multiclass probability predictions.
    """
    loss = float(log_loss(y_true, y_prob))

    if n_classes == 2:
        auc = float(roc_auc_score(y_true, y_prob[:, 1]))
    else:
        auc = float(
            roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")
        )

    return auc, loss