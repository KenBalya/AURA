# AURA Modular Implementation

This package refactors the original experiment files into a modular framework structure with strategy-based providers.

## Online query

```bash
python examples/online_query.py
```

## Offline KG build

```bash
python examples/offline_build_kg.py
```

Default configuration matches the original experimental scripts:

- Neo4j: `bolt://127.0.0.1:7687`, user `neo4j`, password `YOUR_PASSWORD`, database `your_database`
- IR model: `qwen/qwen3-235b-a22b-2507`
- Generation model: `meta-llama/llama-4-maverick`
- Segmentation model: `qwen/qwen3-235b-a22b-2507`
- KG generation model: `google/gemini-2.5-flash-lite`
- Whisper model: `whisper-1`

Recommended environment variables:

```bash
export OPENROUTER_API_KEY="..."
export OPENAI_API_KEY="..."
export NEO4J_URI="bolt://127.0.0.1:7687"
export NEO4J_USERNAME="neo4j"
export NEO4J_PASSWORD="YOUR_PASSWORD"
export NEO4J_DATABASE="your_database"
```
