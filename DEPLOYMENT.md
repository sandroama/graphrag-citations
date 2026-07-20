# Deployment

This project is **the cheapest of the three** to deploy because Phase 1 runs entirely on CPU with no model weights required (regex extractor + heuristic NLI). HF Spaces free CPU is sufficient for the demo.

1. **Hugging Face Spaces** — best for the live multi-hop QA demo with graph visualization.
2. **Streamlit Community Cloud** — equally good; auto-redeploys from GitHub.
3. **Fly.io / Render / Railway** — for the FastAPI service.
4. **GitHub Pages** — for static evaluation reports.

---

## 1 · Hugging Face Spaces (recommended)

```bash
cd graphrag-citations
git init
git remote add space https://huggingface.co/spaces/<your-user>/graphrag-citations
git add -A && git commit -m "Initial deploy"
git push space main
```

In the Space settings, set the app file path to `hf_space/app.py`, and copy
`hf_space/requirements.txt` to the Space repo root (`cp hf_space/requirements.txt requirements.txt`)
— HF Spaces only reads `requirements.txt` from the repo root.

**No secrets required for Phase 1.** Phase 3 (LLM-based extraction) needs `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`.

---

## 2 · Streamlit Community Cloud

Repo must be public.

```
Streamlit Cloud → New app
Main file path: dashboard/app.py
Python version: 3.11
```

Phase 1 fits comfortably in the 1 GB RAM cap. Phase 5 (DeBERTa-MNLI verifier) needs ~500 MB of model weights — still fits.

---

## 3 · FastAPI service (Fly.io)

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -e .
EXPOSE 8000
CMD ["uvicorn", "graphrag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
fly launch --name graphrag-citations-api --no-deploy
fly deploy
```

Free tier (256 MB RAM, auto-stop) handles Phase 1. Bump to 512 MB for Phase 5.

---

## 4 · GitHub Pages — static eval report

Hosts the per-RQ ablation tables after Phase 4–5.

```bash
mv docs/EVALUATION_REPORT.md docs/index.md
# Settings → Pages → Source: docs/ on main
```

---

## Recommended deployment by phase

| Phase | What to deploy | Where |
|---|---|---|
| Phase 1 (now) | Demo with regex extractor + heuristic verifier | HF Space CPU or Streamlit Cloud (both free) |
| Phase 2 (real embeddings) | + sentence-transformer retrieval | Streamlit Cloud (still under RAM cap) |
| Phase 3 (LLM extraction) | + LLM-based extractor | HF Space (set API key as secret) |
| Phase 4 (multi-hop benchmark) | demo + leaderboard | HF Space + GitHub Pages |
| Phase 5 (real NLI verifier) | + DeBERTa-MNLI | HF Space CPU (still fits) |

---

## Cost notes

This whole project is **CPU-only viable through Phase 5**, so all three deployment paths are free unless you opt into LLM-based extraction (which uses your OpenAI / Anthropic credits).

- HF Spaces CPU: **free**
- Streamlit Cloud: **free**
- Fly.io free tier: **free** (small RAM cap)
- GitHub Pages: **free**
