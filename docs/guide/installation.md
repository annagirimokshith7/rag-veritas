# Installation guide

## 0. Requirements

| Requirement | Minimum | Notes |
|---|---|---|
| Python | 3.10 – 3.12 | tested in CI on 3.10 and 3.12 |
| pip | latest | `python -m pip install --upgrade pip` |
| Internet | needed once | downloads datasets and models from Hugging Face |
| GPU | optional | CPU works for verification-only benchmarks; GPU (4–6 GB VRAM, e.g. RTX 4050/4060) for generation mode |

## 1. Get the code

```bash
git clone https://github.com/annagirimokshith7/rag-veritas
cd rag-veritas
```

## 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

## 3. Install the product

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e ".[dense]"        # dense retriever (sentence-transformers)
pip install -e ".[dev]"          # pytest + dense extras
```

### Install from a released wheel instead (no git needed)

Download `rag_veritas-<version>-py3-none-any.whl` from the
[Releases page](https://github.com/annagirimokshith7/rag-veritas/releases),
then:

```bash
pip install rag_veritas-1.2.0-py3-none-any.whl
```

## 4. Verify the installation

```bash
veritas doctor
```

You should see a table showing what is installed (torch, transformers,
datasets, streamlit, ...) and the configured models. Anything `MISSING` is
fine for verification-only benchmarks; generation mode needs torch + CUDA.

## 5. Hardware notes

- **Verification-only benchmarks** (HaluEval, RAGTruth with pre-generated
  answers) run fully on **CPU** — this is how the published results in
  [Results](../RESULTS.md) were produced.
- **Generation mode** (ask your own questions) uses a 4-bit quantized 3B LLM:
  fits a laptop GPU with 4–6 GB VRAM. Enable with `generator.enabled: true`
  in `configs/default.yaml` (the web app enables it automatically).
