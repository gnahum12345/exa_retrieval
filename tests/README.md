Tests
-----

This folder contains a simple end-to-end test script `e2e.sh` and an `uv.yaml`
manifest for running the test with Astral's `uv` runner.

Run locally (needs python deps installed):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash tests/e2e.sh
```

Run with uv (after installing uv per https://docs.astral.sh/uv/getting-started/installation/):

```bash
uv run tests/uv.yaml
```
