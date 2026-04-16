# Multi-agent fraud detection

Our solution for the Reply AI Agent Challenge 2026 uses LangGraph to identify potentially fraudulent transactions. The pipeline runs in three stages.

1. **Screening** scores anomalies and escalates suspicious cases without calling a language model.
2. **Investigation** uses five LangChain tools to gather profiles, transactions, messages and GPS evidence, including impossible travel checks.
3. **Judgment** reviews the evidence and returns a Pydantic-validated verdict with flagged transaction IDs.

## Run

```bash
python main.py --workers 1
```

This processes one citizen at a time. The default is five concurrent investigations. Add `--ids` followed by space-separated citizen IDs to run a subset.

Each run overwrites `truman_results.csv`, `submission.txt` and `langfuse_session_id.txt`. Check the CSV for `ERROR` verdicts before using the submission. Failed investigations contribute no transaction IDs. See `pipeline.log` for details.
