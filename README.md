<div align="center">

# 📚 Babel

**Long-form book translation with LLMs, whole-book context, and real-time terminology extraction.**

Whole-book context · Real-time glossary · Batch checkpoints · EPUB export

[![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)

</div>

---

## Table of contents

- [Overview](#overview)
- [Features](#features)
- [Quick start](#quick-start)
- [Supported formats](#supported-formats)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [Acknowledgments](#acknowledgments)
- [License](#license)

---

## Overview

Translating entire books with LLMs usually fails in two ways: individual segments lose context from earlier chapters, and character or technical terms change arbitrarily across batches.

Babel solves this by:
1. Generating chapter digests and a book synopsis before translation begins.
2. Extracting terms into a local SQLite database in real-time as each batch finishes, then feeding established terms into subsequent batches.
3. Saving state after every batch so interrupted runs resume without re-translating completed text.

---

## Features

- **Whole-book prescan.** Creates per-chapter digests and a global synopsis before translation, injected into every prompt.
- **Real-time glossary.** Extracts terms, names, and fixed expressions during translation and stores them in SQLite with conflict detection.
- **Batch-level resumption.** Saves progress after every batch. Rerunning the command continues from where it stopped.
- **EPUB structure preservation.** Writes translated text back into the original XHTML templates to keep styling, images, footnotes, and table of contents.
- **Multi-stage quality pipeline.** Optional polishing pass, backtranslation sampling, and an independent whole-book review agent.
- **Bilingual output.** Generates side-by-side or stacked source and translated editions.
- **Multiple LLM providers.** Works with DeepSeek, OpenAI, Google Gemini, OpenRouter, Ollama, vLLM, and OpenAI-compatible endpoints.

---

## Quick start

### Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/)

### Installation

```bash
git clone https://github.com/your-username/babel.git
cd babel
uv sync
```

### Configuration

Set your model API key:

```bash
export MODEL_API_KEY=sk-...
```

Or adjust provider settings, source language, and target language in `config.yaml`.

### Translate a book

```bash
uv run babel translate book.epub
```

The output file is written to `output/` once translation finishes.

### Step-by-step workflow

```bash
# 1. Parse file, analyze style, and run prescan digests
uv run babel prepare book.epub

# 2. Run body translation using the prepared state
uv run babel translate book.epub

# 3. Optional: run independent review against the full glossary
uv run babel review book.epub

# 4. Inspect current progress
uv run babel status book.epub
```

### Useful flags

```bash
uv run babel translate book.epub --bilingual     # export bilingual edition
uv run babel translate book.epub --no-polish     # skip polishing pass
uv run babel translate book.epub --chapter 0     # translate only chapter 0
uv run babel translate book.epub --format txt    # export plain text instead of EPUB
```

---

## Supported formats

| Input | Output |
|---|---|
| EPUB, FB2, TXT, Markdown, HTML, PDF | EPUB (monolingual, bilingual), TXT, HTML, Markdown |

- PDF input requires a `MINERU_API_KEY` for layout conversion. The resulting HTML is cached locally.
- EPUB output preserves original stylesheet rules, images, and navigation links.

---

## Documentation

- [Usage guide](docs/usage.md). Detailed instructions, format options, and resumption workflow.
- [Configuration](docs/configuration.md). Model parameters, prompt tuning, and pipeline switches.
- [Translation pipeline](docs/pipeline.md). Prescan, terminology extraction, and review internals.
- [Contributing](CONTRIBUTING.md). Development setup, tests, and guidelines.

---

## Limitations

- Translation quality depends directly on the chosen LLM model.
- Polishing and review stages make additional API calls and increase run cost.
- PDF conversion depends on the external MinerU API.

---

## Acknowledgments

Babel is based on [wenyi](https://github.com/BigDawnGhost/wenyi) by BigDawnGhost. It builds on the original pipeline design for whole-book context preservation, SQLite glossary tracking, and EPUB reassembly.

---

## License

[MIT](LICENSE)
