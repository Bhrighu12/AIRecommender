# Study Material Recommender

This folder contains a standalone Flask-based recommender service that uses SentenceTransformers to find semantically similar study passages.

## Quick start

1. Create and activate a Python virtual environment (recommended):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r recommender/requirements.txt
```

3. (Optional) Configure environment variables:

- `RECOMMENDER_NUM_SAMPLES`: number of dataset samples to load (default `20000`)
- `RECOMMENDER_MODEL`: sentence-transformers model name (default `sentence-transformers/all-MiniLM-L6-v2`)

4. Run the app:

```powershell
python recommender/app.py
```

## Endpoints

- `GET /` -> status
- `GET /health` -> health check
- `POST /recommend` -> JSON `{"query": "your text", "top_k": 5}`

## Precompute embeddings (offline)

If you want to avoid the initial cost of computing embeddings at runtime, you can precompute them.

From the repository root run these PowerShell commands (they create a venv, install deps into it, and run precompute):

```powershell
python -m venv .venv; .\.venv\Scripts\python -m pip install -r .\recommender\requirements.txt; .\.venv\Scripts\python .\recommender\precompute.py
```

You can set `RECOMMENDER_NUM_SAMPLES` before running to control dataset size, for example:

```powershell
$env:RECOMMENDER_NUM_SAMPLES = '100000'; python -m venv .venv; .\.venv\Scripts\python -m pip install -r .\recommender\requirements.txt; .\.venv\Scripts\python .\recommender\precompute.py
```

This will write `embeddings_{NUM_SAMPLES}.pt` into the `recommender/` folder.

## Notes

- The precompute step downloads a model and dataset and will take several minutes and use significant RAM depending on `RECOMMENDER_NUM_SAMPLES`.
- By default the code and precompute use `RECOMMENDER_NUM_SAMPLES=20000`. You asked to perform the precompute now and postpone increasing to 100,000: the commands above show how to change the env var when you are ready.
- The frontend was updated to call `http://localhost:5000/recommend` by default. You can change this at build time by setting `REACT_APP_RECOMMENDER_URL`.
