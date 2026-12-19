# Colab Doc & OCR Studio MCP

Universal one-click MCP service to run mainstream open-source **Full Document Parsing**, **Vision-Language & High-Precision OCR**, and **Structured JSON Extraction** models on Google Colab GPUs from macOS, Linux, or Windows — zero local repo cloning required.

## Built-in Open-Source Models (All Ungated!)

### 1. Full Document Parsing (`doc_parse`)
Converts PDF, DOCX, PPTX, HTML, PNG, JPG, and TIFF files into clean Markdown, JSON, HTML, or TXT with layout recovery, reading order, tables, formulas, and optional extracted figures.

| Preset | Repo / Engine | Highlights |
|---|---|---|
| `docling` | `ds4sd/docling-models` | Default Apache-2.0 IBM Docling v2 `DocumentConverter` (PDF, DOCX, PPTX, HTML, images, tables, formulas, code blocks) |
| `marker` | `datalab-to/marker` | Marker v2 `PdfConverter` — SOTA PDF, LaTeX equations, multi-column layouts & structured tables |
| `mineru` | `opendatalab/MinerU` | MinerU v4 (`mineru-kit parse`) — SOTA Chinese & English academic papers, financial reports, complex tables & LaTeX |
| `pymupdf4llm` | `pymupdf/pymupdf4llm` | Blazing-fast digital PDF-to-Markdown fallback with table & figure extraction |
| `demo` | `builtin/demo` | Zero-weight smoke test for instant connectivity & roundtrip verification |

### 2. Vision-Language & High-Precision OCR (`doc_ocr`)
Reads scanned pages, receipts, invoices, contracts, tables, math formulas, screenshots, and handwritten notes from **images or PDFs** (PDFs are automatically rendered page-by-page at configurable DPI).

| Preset | Hugging Face / Repo | Highlights |
|---|---|---|
| `qwen2.5-vl-3b` | `Qwen/Qwen2.5-VL-3B-Instruct` | Default Apache-2.0 VLM — fast, high-accuracy Chinese/English/table/formula OCR |
| `qwen2.5-vl-7b` | `Qwen/Qwen2.5-VL-7B-Instruct` | Flagship 7B VLM OCR with automatic `bnb-4bit` on <=26 GB GPUs (L4/T4) |
| `got-ocr-2.0` | `stepfun-ai/GOT-OCR-2.0-hf` | Native Transformers GOT-OCR 2.0 supporting `format_mode="plain"` or `"formatted"` Markdown/LaTeX |
| `trocr-large-printed` | `microsoft/trocr-large-printed` | Transformer OCR specialized for printed text lines & cropped regions |
| `trocr-large-handwritten` | `microsoft/trocr-large-handwritten` | Transformer OCR specialized for handwritten notes & cursive text |
| `easyocr` | `JaidedAI/EasyOCR` | 80+ languages bounding-box OCR returning text, polygon coordinates & confidences |
| `custom-vlm-ocr` | Any HF `model_id` | Arbitrary Hugging Face Image-Text-to-Text VLM checkpoint |

### 3. Structured JSON Extraction (`doc_extract`)
Extracts clean typed JSON objects/tables from invoices, receipts, contracts, resumes, charts, or multi-page PDFs according to a user-provided `schema` and/or `instruction`.

| Preset | Hugging Face Repo | Highlights |
|---|---|---|
| `qwen2.5-vl-3b` | `Qwen/Qwen2.5-VL-3B-Instruct` | Default fast schema-guided JSON extraction |
| `qwen2.5-vl-7b` | `Qwen/Qwen2.5-VL-7B-Instruct` | Complex multi-table & dense form JSON extraction (auto `bnb-4bit` on L4/T4) |
| `custom-vlm-ocr` | Any HF `model_id` | Custom Vision-Language model extraction |

## All 12 MCP Tools
- `doc_list_models`, `doc_doctor`, `doc_sessions`, `doc_status`
- `doc_start_session`, `doc_parse`, `doc_ocr`, `doc_extract`
- `doc_job_status`, `doc_job_cancel`, `doc_restart_kernel`, `doc_stop_session`

## Quick Start
```bash
# 1. Authenticate Google Colab once
uvx --from google-colab-cli colab --auth oauth2 sessions

# 2. Launch MCP server directly via uvx
uvx --from git+https://github.com/juliusyolo/colab-doc-ocr-studio-mcp@v1.0.0 colab-doc-ocr-studio-mcp
```
