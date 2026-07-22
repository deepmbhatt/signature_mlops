FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    MODEL_PATH=/app/best_triplet_model.pt

RUN useradd --create-home --uid 1000 user
WORKDIR /app
COPY --chown=user:user pyproject.toml setup.cfg ruff.toml ./
COPY --chown=user:user backend ./backend
COPY --chown=user:user ml ./ml
COPY --chown=user:user best_triplet_model.pt ./best_triplet_model.pt
RUN pip install --no-cache-dir .
USER user
EXPOSE 7860
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1", "--proxy-headers"]

