# Predictive Process Engine

Predicts the next activity, remaining time and delay risk of a running case.

## Run
    pip install -r requirements.txt
    python predictive_process_engine.py              # sample data
    python predictive_process_engine.py events.csv   # your data

CSV columns: case_id, activity, timestamp (optional: priority, amount).
Use completed cases only.
