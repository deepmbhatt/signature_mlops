# SignaSure — Signature Verification MLOps Platform

Phase 1 packages the existing triplet-trained ResNet-18 Siamese encoder as Model
V1 and provides enrollment, 1:1 verification, human review, monitoring, and
drift evidence. “No match” is a similarity decision, not legal proof of forgery.

## Repository map

```text
frontend/       React/Vite authenticated application
backend/        FastAPI application, services, ports, and adapters
ml/             Frozen inference, quality, calibration, and drift package
database/       Supabase schema, indexes, RLS, and private storage policies
docs/           Requirements, report template, ADRs, and Mermaid diagrams
infrastructure/ Hugging Face Space metadata
```

The research notebooks and datasets remain at the repository root. Model V1 is
`best_triplet_model.pt` (SHA-256 `a155e993…e76e5f61`); inference uses 224×224
grayscale-to-RGB preprocessing, 128-dimensional normalized embeddings, and mean
of the nearest three reference distances.

## Run locally

Python 3.11 and Node 22 are recommended.

```bash
cp backend/.env.example backend/.env
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
uvicorn backend.app.main:app --reload --port 8000
```

In a second terminal:

```bash
cp frontend/.env.example frontend/.env
cd frontend
npm install
npm run dev
```

Development defaults to a fake user when no bearer token is sent, but loads the
real checkpoint. To test real authentication locally, set `DEV_AUTH_BYPASS=false`
in both environment files and configure Supabase.

## Configure Supabase

1. Create a project and apply `database/migrations/0001_phase1.sql` in the SQL
   editor or with the Supabase CLI.
2. Enable email/password authentication and create a test account.
3. Confirm the private `signatures` bucket exists and all tables show RLS enabled.
4. Put only the project URL and anon key in frontend variables. Never expose the
   service-role key.
5. Set the same URL and anon key on the backend. Every repository/storage call
   forwards the signed-in user JWT, making RLS authoritative.

Before public deployment, run calibration on writer-disjoint validation trials:

```bash
python -m ml.src.evaluate validation_distances.csv
```

Replace provisional threshold values in backend deployment variables only after
the generated review band satisfies the configured FAR/FRR targets. Generate
`baseline_statistics.json` from the same frozen Dataset A split.

## Deploy

- Backend: create a Docker Hugging Face Space, copy the metadata from
  `infrastructure/huggingface/README.md`, and configure production variables in
  Space settings. The container listens on port 7860 with one worker.
- Frontend: import `frontend/` into Vercel, configure the three `VITE_*`
  variables, and set `VITE_DEV_AUTH_BYPASS=false`.
- Supabase: add the Vercel URL to Auth redirect URLs and set backend CORS to that
  exact origin.
- GitHub: add `HF_TOKEN`, `HF_SPACE_REPO`, and `API_HEALTH_URL` secrets. Vercel
  may deploy through its Git integration; the workflow deploys and checks the
  Space.

## Validate

```bash
pytest ml/tests backend/tests -q
ruff check backend ml
cd frontend && npm test && npm run build
docker build -t signature-api .
```

The final release gate is in `docs/requirements/phase1_acceptance.md`. Accuracy
and classification metrics use approved feedback only; the dashboard discloses
its reviewed denominator and decisive-prediction coverage.

