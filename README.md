# SignaSure — Signature Verification MLOps Platform

Phase 1 packages the existing triplet-trained ResNet-18 Siamese encoder as Model
V1 and provides enrollment, 1:1 verification, human review, monitoring, and
drift evidence. “No match” is a similarity decision, not legal proof of forgery.

Phase 2A keeps Model V1 frozen and adds robust, versioned user-adaptive threshold
profiles. Adaptive decisions run in shadow mode by default so reviewed evidence
can be compared against the global production decision before promotion.

Phase 2B adds a V1-initialized dynamic-loss training pipeline, leakage-safe four-way
evaluation on Dataset A and external Dataset B, an automated shadow-release gate,
and model-versioned reference re-embedding. It is not scientifically complete until
the real datasets are restored and the generated evidence passes the release gate.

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

1. Create a project and apply every file in `database/migrations/` in numeric
   order in the SQL editor or with the Supabase CLI. Phase 2B also requires `0004`.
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

Phase 2A backend variables have safe defaults and can be overridden on Render:

```text
ADAPTIVE_THRESHOLD_ENABLED=true
ADAPTIVE_SHADOW_MODE=true
ADAPTIVE_MINIMUM_REFERENCES=3
ADAPTIVE_SHRINKAGE_C=10
ADAPTIVE_MAD_MULTIPLIER=3
ADAPTIVE_FALSE_ACCEPT_WEIGHT=0.7
ADAPTIVE_MINIMUM_ACCEPT_RATIO=0.65
ADAPTIVE_MAXIMUM_ACCEPT_RATIO=1.15
ADAPTIVE_MAXIMUM_REJECT_RATIO=1.15
```

Keep shadow mode enabled until `docs/requirements/phase2_acceptance.md` passes.

## Phase 2B experiment

The complete procedure and current missing-data status are in
`docs/requirements/phase2b_runbook.md`. Once Dataset A and Dataset B are present:

```bash
python -m ml.src.train_v2 --config ml/configs/model_v2.yaml --validate-only
python -m ml.src.train_v2 --config ml/configs/model_v2.yaml
python -m ml.src.evaluate_v2 --config ml/configs/evaluation_v2.yaml
python -m ml.src.evaluate_v2 --config ml/configs/evaluation_dataset_b.yaml
python -m ml.src.release_v2 \
  --candidate-manifest ml/artifacts/model_v2_manifest.json \
  --dataset-a-report ml/artifacts/model_v2_four_way_summary.json \
  --dataset-b-report ml/artifacts/dataset_b_four_way_summary.json
```

Training produces a candidate, not an active model. Dataset B and the automated release
gate are mandatory before V2 reference re-embedding or shadow deployment.

## Deploy
After deploying `0003` and `0004`, call `POST /api/v1/verification-profiles/recalculate-eligible`
once with a signed-in bearer token to backfill people enrolled before Phase 2.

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
its reviewed denominator and decisive-prediction coverage. Phase 2 release gates
are documented in `docs/requirements/phase2_acceptance.md`.

