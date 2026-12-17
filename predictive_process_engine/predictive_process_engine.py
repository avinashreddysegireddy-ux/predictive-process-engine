"""
Predictive Process Engine (simple base version)

For a running case it predicts:
  1. the next activity
  2. the remaining time (hours)
  3. the risk of the case being delayed

Install : pip install pandas numpy scikit-learn
Run     : python predictive_process_engine.py              (uses sample data)
          python predictive_process_engine.py events.csv   (uses your data)

CSV columns: case_id, activity, timestamp  (optional: priority, amount)
The CSV must contain completed cases only.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import train_test_split


# 1. Data --------------------------------------------------------------------
def generate_sample_log(n_cases=1500, seed=42):
    """Create a synthetic order-handling event log."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_cases):
        priority = int(rng.integers(0, 2))            # 1 = urgent
        amount = float(round(rng.uniform(100, 10000), 2))
        path = ["Create Order", "Check Credit"]
        if amount > 6000:
            path.append("Manager Approval")
        while rng.random() < 0.2:                     # rework loop
            path += ["Request Info", "Check Credit"]
        path += ["Pack Items", "Ship Order", "Close Order"]

        time = pd.Timestamp("2026-01-01") + pd.Timedelta(hours=i)
        for activity in path:
            rows.append((f"C{i:04d}", activity, time, priority, amount))
            mean = {"Manager Approval": 24, "Request Info": 36}.get(activity, 6)
            time += pd.Timedelta(hours=rng.gamma(2, mean / 2) * (0.6 if priority else 1))
    return pd.DataFrame(rows, columns=["case_id", "activity", "timestamp", "priority", "amount"])


def load_log(path):
    log = pd.read_csv(path, parse_dates=["timestamp"])
    missing = {"case_id", "activity", "timestamp"} - set(log.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    for column in ("priority", "amount"):
        if column not in log.columns:
            log[column] = 0
    return log


# 2. Features ----------------------------------------------------------------
def prefix_features(case, k, activities):
    """Features that use only the first k events of a case."""
    seen = case.iloc[:k]
    names = list(seen["activity"])
    times = seen["timestamp"]
    features = {
        "step": k,
        "elapsed_h": (times.iloc[-1] - times.iloc[0]).total_seconds() / 3600,
        "since_prev_h": (times.iloc[-1] - times.iloc[-2]).total_seconds() / 3600 if k > 1 else 0,
        "priority": seen["priority"].iloc[0],
        "amount": seen["amount"].iloc[0],
    }
    for a in activities:
        features[f"count_{a}"] = names.count(a)
        features[f"last_{a}"] = int(names[-1] == a)
    return features


def build_dataset(log, activities):
    """One training row for every unfinished prefix of every case."""
    X, targets = [], []
    for case_id, case in log.groupby("case_id", sort=False):
        start, end = case["timestamp"].iloc[0], case["timestamp"].iloc[-1]
        for k in range(1, len(case)):
            X.append(prefix_features(case, k, activities))
            targets.append({
                "next": case["activity"].iloc[k],
                "remaining_h": (end - case["timestamp"].iloc[k - 1]).total_seconds() / 3600,
                "total_h": (end - start).total_seconds() / 3600,
            })
    return pd.DataFrame(X), pd.DataFrame(targets)


# 3. Engine ------------------------------------------------------------------
class PredictiveProcessEngine:
    def __init__(self):
        params = dict(n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=-1)
        self.next_model = RandomForestClassifier(**params)
        self.time_model = RandomForestRegressor(**params)
        self.delay_model = RandomForestClassifier(**params)

    def fit(self, log):
        log = log.sort_values(["case_id", "timestamp"], kind="stable")
        self.activities = sorted(log["activity"].unique())
        X, y = build_dataset(log, self.activities)

        # "Delayed" = slower than 75% of the training cases
        durations = log.groupby("case_id")["timestamp"].agg(lambda t: t.max() - t.min())
        self.delay_limit_h = durations.quantile(0.75).total_seconds() / 3600
        delayed = y["total_h"] > self.delay_limit_h

        self.next_model.fit(X, y["next"])
        self.time_model.fit(X, y["remaining_h"])
        self.delay_model.fit(X, delayed)
        return self

    def evaluate(self, log):
        log = log.sort_values(["case_id", "timestamp"], kind="stable")
        X, y = build_dataset(log, self.activities)
        delayed = y["total_h"] > self.delay_limit_h
        return {
            "Next activity accuracy": accuracy_score(y["next"], self.next_model.predict(X)),
            "Remaining time error (hours)": mean_absolute_error(y["remaining_h"], self.time_model.predict(X)),
            "Delay risk ROC AUC": roc_auc_score(delayed, self.delay_model.predict_proba(X)[:, 1]),
        }

    def predict(self, running_case):
        case = running_case.sort_values("timestamp", kind="stable")
        X = pd.DataFrame([prefix_features(case, len(case), self.activities)])
        probs = self.next_model.predict_proba(X)[0]
        best = probs.argmax()
        return {
            "next_activity": str(self.next_model.classes_[best]),
            "confidence": round(float(probs[best]), 2),
            "remaining_hours": round(float(self.time_model.predict(X)[0]), 1),
            "delay_risk": round(float(self.delay_model.predict_proba(X)[0, 1]), 2),
        }


# 4. Demo --------------------------------------------------------------------
def main():
    log = load_log(sys.argv[1]) if len(sys.argv) > 1 else generate_sample_log()

    # Split by case, so one case is never in both training and testing
    train_ids, test_ids = train_test_split(log["case_id"].unique(), test_size=0.2, random_state=42)
    train = log[log["case_id"].isin(train_ids)]
    test = log[log["case_id"].isin(test_ids)]

    engine = PredictiveProcessEngine().fit(train)

    print("=== Model performance on unseen cases ===")
    for name, value in engine.evaluate(test).items():
        print(f"{name}: {value:.2f}")

    # Pretend one test case is still running: show only its first half
    case = test[test["case_id"] == test_ids[0]].sort_values("timestamp")
    running = case.iloc[: max(1, len(case) // 2)]

    print(f"\n=== Prediction for running case {test_ids[0]} ===")
    print("Steps so far:", " -> ".join(running["activity"]))
    for name, value in engine.predict(running).items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
