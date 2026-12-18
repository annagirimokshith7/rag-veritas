# Installation guide

## 0. Requirements

| Requirement | Minimum | Notes |
|---|---|---|
| Python | 3.10 – 3.12 | tested in CI on 3.10 and 3.12 |
| pip | latest | `python -m pip install --upgrade pip` |
| Internet | needed once | downloads datasets and models from Hugging Face |
| GPU | optional | CPU works for verification-only benchmarks; GPU (4–6 GB VRAM, e.g. RTX 4050/4060) for generation mode |

## 1. Get the code

### Option A — one-click installer (recommended, no git needed)

Download the installer for your system from the
[latest release](https://github.com/annagirimokshith7/rag-veritas/releases/latest)
(or use these permanent buttons):

[![Download Windows](https://img.shields.io/badge/Download-Windows-0078D6?logo=windows&logoColor=white)](https://github.com/annagirimokshith7/rag-veritas/releases/latest/download/install.bat)
[![Download Linux / macOS](https://img.shields.io/badge/Download-Linux%20%2F%20macOS-FCC624?logo=linux&logoColor=black)](https://github.com/annagirimokshith7/rag-veritas/releases/latest/download/install.sh)

Then run it:

```bash
bash install.sh          # Linux / macOS
```
```bat
install.bat              # Windows (double-click works too)
```

The installer downloads the **latest released wheel**, installs it into a
private virtual environment (`~/rag-veritas` / `%USERPROFILE%\rag-veritas`),
runs `veritas doctor`, and **starts the web app**. Re-running the same
installer later updates to the newest release — nothing else to remember.

### Option B — install from source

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

## 6. One-click installers and the `veritas` command

The installers (`install.bat` / `install.sh`) create a private virtual
environment, so the `veritas` command is not on your system PATH by default:

- **Windows**: run the `rag-veritas.bat` launcher the installer creates
  (`%USERPROFILE%\rag-veritas\rag-veritas.bat`), e.g.
  `rag-veritas.bat app`. Or activate first:
  `& "$env:USERPROFILE\rag-veritas\.venv\Scripts\Activate.ps1"`, then use
  `veritas`.
- **Linux/macOS**: the installer links `veritas` into `~/.local/bin` when it
  exists; otherwise use `~/rag-veritas/.venv/bin/veritas` or activate with
  `source ~/rag-veritas/.venv/bin/activate`.
