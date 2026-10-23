# ML Pokémon Card Data Pipeline

Data acquisition for a card **condition-assessment and online-arbitrage** project.
Iteration 1 only: collect the data, no models yet.

## → Read [`masterplan.md`](masterplan.md)

It is the **only** document in this repo, deliberately. Scope, decisions, budgets, schema,
quick-start, adapter references, GUI guide and known gotchas are all inside it.

| Start with | Section |
|---|---|
| What this is / demo scope | §0–§2 |
| How to run it | §23 |
| Why decisions were made | §3, §19 |
| Data model | §8–§9 |
| Adapter internals | §25–§26 |

```bash
make status     # what's in the store
make usage      # live API quota
make test       # 34 unit tests
make setup-gui && make gui    # Streamlit GUI on :8501
```

Requires `.env` with `SOLDCOMPS_API_KEY` — copy `.env.example`, never commit the real key.
