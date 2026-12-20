# DriftSense dashboard

React + TypeScript (Vite). It talks to the DriftSense API on port 8000; in development,
Vite forwards `/health`, `/score`, `/templates`, `/replay` and `/ws` there (see `vite.config.ts`).

```powershell
uv run uvicorn driftsense.serve.app:app --port 8000   # terminal 1, in the project root
cd frontend; npm install; npm run dev                  # terminal 2
```

Then open http://localhost:5173.
