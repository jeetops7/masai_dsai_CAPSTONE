"""Part D: churn model, leakage check, model comparison and an outreach threshold chosen in rupees.

Usage:  python part_d_model.py
Reads outputs/subscriber_features.csv in file order (never sorted or shuffled); every seed is 42.
"""
import json

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
LEAKS = ["retention_offer_declined", "cancellation_reason"]
LEAK_AUC = 0.90

THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
CONTACT_COST = 500        # INR per subscriber called
SAVE_RATE = 0.35          # share of contacted churners who stay
RETAINED_VALUE = 4800     # INR per subscriber kept


def write_json(obj, name):
    with open("outputs/" + name, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def write_csv(rows, columns, name, decimals=None):
    df = pd.DataFrame(rows, columns=columns)
    if decimals is not None:
        df = df.round(decimals)
    df.to_csv("outputs/" + name, index=False)
    print("\n" + name + "\n" + df.to_string(index=False))
    return df


def load():
    df = pd.read_csv("outputs/subscriber_features.csv")
    for col in ["tickets_90d", "high_priority_tickets"]:
        df[col] = df[col].fillna(0)                       # no row in the join means no ticket
    X = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, drop_first=True).astype(float)
    return df, X, df["churned"]


def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def logistic(**kwargs):
    return LogisticRegression(max_iter=1000, random_state=SEED, **kwargs)


def folds():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def split(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


# ---------------------------------------------------------------- Task 2: leakage

def leakage_scan(df):
    rows = []
    for col in NUMERIC + LEAKS:
        if col == "cancellation_reason":
            values = df[col].notna().astype(int)          # 1 when a reason was written down
        else:
            values = df[col].fillna(df[col].median())
        auc = roc_auc_score(df["churned"], values)
        auc = max(auc, 1 - auc)
        rows.append((col, round(auc, 4), str(bool(auc >= LEAK_AUC)).lower()))
    write_csv(rows, ["feature", "single_feature_auc", "flagged"], "leakage_scan.csv")


def leakage_models(df, X, y):
    leaky = X.assign(retention_offer_declined=df["retention_offer_declined"].astype(float),
                     cancellation_reason=df["cancellation_reason"].notna().astype(float))
    rows = []
    for variant, data in [("clean", X), ("with_leaks", leaky)]:
        X_train, X_test, y_train, y_test = split(data, y)
        model = pipe(logistic()).fit(X_train, y_train)
        size = np.sort(np.abs(model[-1].coef_[0]))
        rows.append((variant, roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), size[-1],
                     np.median(size[:-1])))
    write_csv(rows, ["variant", "test_auc", "largest_abs_coefficient", "median_abs_other_coefficients"],
              "leakage_model_comparison.csv", 4)


# ---------------------------------------------------------------- Task 3: model families

def model_zoo():
    zoo = {"lr": logistic()}
    for k in (3, 5, 7, 9, 11):
        zoo["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)
    zoo["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    zoo["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    zoo["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    zoo["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
    for n in (10, 20, 50, 100):
        zoo["rf_%d" % n] = RandomForestClassifier(n_estimators=n, random_state=SEED)
    for rate in (0.1, 0.5):
        zoo["gb_lr%s" % rate] = GradientBoostingClassifier(learning_rate=rate, max_depth=3, n_estimators=100,
                                                           random_state=SEED)
    return zoo


def compare_models(X_train, y_train):
    rows = []
    for name, model in model_zoo().items():
        cv = cross_validate(pipe(model), X_train, y_train, cv=folds(), scoring=["f1", "roc_auc", "accuracy"],
                            return_train_score=True)
        f1, auc = cv["test_f1"], cv["test_roc_auc"]
        f1_sd, auc_sd = f1.std(ddof=1), auc.std(ddof=1)
        rows.append((name, f1.mean(), f1_sd, auc.mean(), auc_sd, auc.mean() - 2 * auc_sd, auc.mean() + 2 * auc_sd,
                     cv["test_accuracy"].mean(), cv["train_accuracy"].mean(), cv["fit_time"].mean()))
    write_csv(rows, ["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std", "cv_auc_low", "cv_auc_high",
                     "cv_accuracy_mean", "train_accuracy_mean", "fit_seconds_mean"], "model_comparison.csv", 4)


# ---------------------------------------------------------------- Task 4: imbalance

def compare_imbalance(X_train, X_test, y_train, y_test):
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X_train)
    A_train, A_test = prep.transform(X_train), prep.transform(X_test)
    A_smote, y_smote = SMOTE(random_state=SEED).fit_resample(A_train, y_train)      # training rows only
    fits = {
        "none": logistic().fit(A_train, y_train),
        "class_weight_balanced": logistic(class_weight="balanced").fit(A_train, y_train),
        "smote": logistic().fit(A_smote, y_smote),
    }
    rows, money = [], []
    for name, model in fits.items():
        pred, prob = model.predict(A_test), model.predict_proba(A_test)[:, 1]
        rows.append((name, accuracy_score(y_test, pred), precision_score(y_test, pred), recall_score(y_test, pred),
                     f1_score(y_test, pred), roc_auc_score(y_test, prob)))
        tp, fp = int(((pred == 1) & (y_test == 1)).sum()), int(((pred == 1) & (y_test == 0)).sum())
        money.append((name, tp, fp, net_value(tp, fp, CONTACT_COST)))
    write_csv(rows, ["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"], "imbalance_comparison.csv", 4)
    # the same three models in rupees, for README answer D-3
    write_csv(money, ["strategy", "tp", "fp", "net_value_inr"], "imbalance_net_value.csv")
    return len(y_smote), int(y_smote.sum())


# ---------------------------------------------------------------- Task 5: threshold by money

def net_value(tp, fp, contact_cost):
    return int(round(tp * SAVE_RATE * RETAINED_VALUE - (tp + fp) * contact_cost))


def threshold_rows(y_true, prob, contact_cost):
    rows = []
    for t in THRESHOLDS:
        called = prob >= t
        tp, fp = int((called & (y_true == 1)).sum()), int((called & (y_true == 0)).sum())
        fn = int((~called & (y_true == 1)).sum())
        rows.append((t, tp, fp, fn, round(tp / (tp + fp), 4) if tp + fp else 0.0, round(tp / (tp + fn), 4),
                     round(2 * tp / (2 * tp + fp + fn), 4), net_value(tp, fp, contact_cost)))
    return rows


def choose_threshold(y_test, prob):
    cols = ["threshold", "tp", "fp", "fn", "precision", "recall", "f1", "net_value_inr"]
    table = write_csv(threshold_rows(y_test, prob, CONTACT_COST), cols, "threshold_table.csv")
    best = table.loc[table["net_value_inr"].idxmax()]
    best_f1 = table.loc[table["f1"].idxmax()]             # idxmax keeps the first, so the lower threshold on a tie
    write_json({"threshold": float(best["threshold"]), "net_value_inr": int(best["net_value_inr"]),
                "f1_optimal_threshold": float(best_f1["threshold"]),
                "net_value_at_f1_optimal_inr": int(best_f1["net_value_inr"])}, "chosen_threshold.json")
    # what-if for README answer D-4: the same table with the contact cost doubled
    write_csv(threshold_rows(y_test, prob, 2 * CONTACT_COST), cols, "threshold_table_double_cost.csv")
    return float(best["threshold"])


# ---------------------------------------------------------------- Task 6: coefficients and scores

def score_everyone(df, X, y, threshold):
    prob = cross_val_predict(pipe(logistic()), X, y, cv=folds(), method="predict_proba")[:, 1].round(4)
    band = np.select([prob >= threshold, prob >= threshold / 2], ["High", "Medium"], default="Low")
    scores = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": prob, "risk_band": band})
    scores.to_csv("outputs/churn_scores.csv", index=False)
    by_band = y.groupby(band)
    order = ["High", "Medium", "Low"]
    summary = {"oof_roc_auc": round(float(roc_auc_score(y, prob)), 4), "threshold": threshold,
               "rows_per_band": {b: int(by_band.size()[b]) for b in order},
               "churn_rate_per_band": {b: round(float(by_band.mean()[b]), 4) for b in order}}
    write_json(summary, "churn_scores_summary.json")
    print("\nchurn_scores_summary.json\n", summary)


def main():
    df, X, y = load()
    X_train, X_test, y_train, y_test = split(X, y)

    leakage_scan(df)
    leakage_models(df, X, y)
    compare_models(X_train, y_train)
    smote_rows, smote_churners = compare_imbalance(X_train, X_test, y_train, y_test)

    lazy = np.zeros(len(y_test), dtype=int)
    write_json({"train_rows": len(y_train), "test_rows": len(y_test), "train_churners": int(y_train.sum()),
                "test_churners": int(y_test.sum()), "lazy_accuracy": round(float(accuracy_score(y_test, lazy)), 4),
                "lazy_recall": float(recall_score(y_test, lazy)), "smote_train_rows": smote_rows,
                "smote_train_churners": smote_churners}, "split_and_baseline.json")

    model = pipe(logistic()).fit(X_train, y_train)
    threshold = choose_threshold(y_test, model.predict_proba(X_test)[:, 1])
    write_csv(list(zip(X.columns, model[-1].coef_[0])), ["feature", "coefficient"], "lr_coefficients.csv", 4)
    score_everyone(df, X, y, threshold)


if __name__ == "__main__":
    main()
