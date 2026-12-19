"""Registry of mainstream open-source document parsing, OCR, and structured JSON extraction models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class DocModelSpec:
    key: str
    task: str  # Primary task: "parse" | "ocr" | "all"
    tasks: Tuple[str, ...]  # Supported tasks among ("parse", "ocr", "extract")
    display_name: str
    family: str
    backend: str
    repo_id: str
    license: str
    gated: bool
    recommended_gpu: str
    min_gpu: str
    capabilities: Tuple[str, ...]
    input_formats: Tuple[str, ...] = ()
    languages: Tuple[str, ...] = ()
    notes: str = ""
    extra_defaults: Dict[str, Any] = field(default_factory=dict)


DEFAULT_PARSE_MODEL = "docling"
DEFAULT_OCR_MODEL = "qwen2.5-vl-3b"
DEFAULT_EXTRACT_MODEL = "qwen2.5-vl-3b"

DOC_MODELS: Dict[str, DocModelSpec] = {
    # =========================================================================
    # PARSE — Full Document Layout, Tables, Formulas & Reading-Order Conversion
    # =========================================================================
    "docling": DocModelSpec(
        key="docling",
        task="parse",
        tasks=("parse",),
        display_name="IBM Docling v2 (Layout, Tables, Formulas, PDF/DOCX/PPTX/HTML/Images)",
        family="docling",
        backend="docling",
        repo_id="ds4sd/docling-models",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=(
            "parse",
            "layout_analysis",
            "table_structure",
            "reading_order",
            "ocr",
            "formulas",
            "code_blocks",
            "image_extraction",
            "markdown",
            "json",
            "html",
        ),
        input_formats=("pdf", "docx", "pptx", "xlsx", "html", "png", "jpg", "jpeg", "tiff"),
        languages=("en", "zh", "ja", "ko", "de", "fr", "es", "multilingual"),
        notes="Default ungated Apache-2.0 IBM Docling DocumentConverter supporting PDF, DOCX, PPTX, HTML, and scanned images with structured table & layout recovery.",
    ),
    "marker": DocModelSpec(
        key="marker",
        task="parse",
        tasks=("parse",),
        display_name="Marker v2 (SOTA PDF/LaTeX/Multi-Column/Equation Markdown Converter)",
        family="marker",
        backend="marker",
        repo_id="datalab-to/marker",
        license="Apache-2.0 / OpenRAIL-M",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=(
            "parse",
            "layout_analysis",
            "equations_latex",
            "multi_column",
            "table_structure",
            "ocr",
            "image_extraction",
            "markdown",
            "json",
            "html",
        ),
        input_formats=("pdf", "png", "jpg", "jpeg", "tiff", "docx", "pptx", "epub", "html"),
        languages=("multilingual", "90+ languages"),
        notes="High-accuracy Marker v2 PdfConverter with Indra ONNX + Surya layout/OCR, inline math, equations, tables, and clean Markdown/JSON/HTML output.",
    ),
    "mineru": DocModelSpec(
        key="mineru",
        task="parse",
        tasks=("parse",),
        display_name="MinerU v4 (Academic Papers, Financial Reports, ZH/EN Tables & LaTeX)",
        family="mineru",
        backend="mineru",
        repo_id="opendatalab/MinerU",
        license="MinerU-Open-Source",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=(
            "parse",
            "layout_analysis",
            "equations_latex",
            "table_structure",
            "ocr",
            "chinese_english_sota",
            "academic_papers",
            "financial_reports",
            "markdown",
            "json",
        ),
        input_formats=("pdf", "png", "jpg", "jpeg", "docx", "pptx"),
        languages=("en", "zh", "ja", "ko", "multilingual"),
        notes="OpenDataLab MinerU v4 stateless parser (`mineru-kit parse`) excelling at complex Chinese/English academic papers, financial filings, tables, and LaTeX.",
    ),
    "pymupdf4llm": DocModelSpec(
        key="pymupdf4llm",
        task="parse",
        tasks=("parse",),
        display_name="PyMuPDF4LLM (Ultra-Fast Digital PDF-to-Markdown)",
        family="pymupdf",
        backend="pymupdf4llm",
        repo_id="pymupdf/pymupdf4llm",
        license="AGPL-3.0",
        gated=False,
        recommended_gpu="CPU",
        min_gpu="CPU",
        capabilities=(
            "parse",
            "fast_digital_pdf",
            "table_extraction",
            "image_extraction",
            "markdown",
            "json",
            "txt",
        ),
        input_formats=("pdf",),
        languages=("multilingual",),
        notes="Blazing-fast CPU/GPU-optional digital PDF-to-Markdown converter with reading-order heuristics, page chunking, and table extraction.",
    ),
    # =========================================================================
    # OCR & EXTRACT — Vision-Language & High-Precision OCR + JSON Extraction
    # =========================================================================
    "qwen2.5-vl-3b": DocModelSpec(
        key="qwen2.5-vl-3b",
        task="ocr",
        tasks=("ocr", "extract"),
        display_name="Qwen2.5-VL 3B Instruct (Fast Accurate VLM OCR & Structured JSON Extraction)",
        family="qwen25_vl",
        backend="qwen_vl",
        repo_id="Qwen/Qwen2.5-VL-3B-Instruct",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=(
            "ocr",
            "extract",
            "structured_json",
            "markdown",
            "latex_formulas",
            "tables",
            "receipts_invoices",
            "handwriting",
            "custom_prompt",
            "multilingual",
        ),
        input_formats=("png", "jpg", "jpeg", "webp", "bmp", "tiff", "pdf"),
        languages=("en", "zh", "ja", "ko", "es", "fr", "de", "multilingual"),
        notes="Default ungated Apache-2.0 Vision-Language model for high-precision Chinese/English/table/formula OCR and schema-guided structured JSON extraction.",
    ),
    "qwen2.5-vl-7b": DocModelSpec(
        key="qwen2.5-vl-7b",
        task="ocr",
        tasks=("ocr", "extract"),
        display_name="Qwen2.5-VL 7B Instruct (Flagship VLM OCR & Complex Extraction, Auto 4-bit)",
        family="qwen25_vl",
        backend="qwen_vl",
        repo_id="Qwen/Qwen2.5-VL-7B-Instruct",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="A100",
        min_gpu="L4",
        capabilities=(
            "ocr",
            "extract",
            "structured_json",
            "markdown",
            "latex_formulas",
            "complex_tables",
            "charts",
            "receipts_invoices",
            "handwriting",
            "custom_prompt",
            "multilingual",
        ),
        input_formats=("png", "jpg", "jpeg", "webp", "bmp", "tiff", "pdf"),
        languages=("en", "zh", "ja", "ko", "es", "fr", "de", "multilingual"),
        notes="Flagship 7B Qwen2.5-VL for dense tables, multi-column scans, and complex JSON extraction; auto-uses bnb-4bit on <=26 GB GPUs (L4/T4) when quantization='auto'.",
    ),
    "got-ocr-2.0": DocModelSpec(
        key="got-ocr-2.0",
        task="ocr",
        tasks=("ocr",),
        display_name="GOT-OCR 2.0 HF (Plain & Formatted Markdown/LaTeX End-to-End OCR)",
        family="got_ocr",
        backend="got_ocr",
        repo_id="stepfun-ai/GOT-OCR-2.0-hf",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=(
            "ocr",
            "plain_ocr",
            "formatted_markdown_latex",
            "tables",
            "math_formulas",
            "scene_text",
        ),
        input_formats=("png", "jpg", "jpeg", "webp", "bmp", "tiff", "pdf"),
        languages=("en", "zh"),
        notes="Native Hugging Face Transformers GOT-OCR 2.0 supporting both `format_mode='plain'` and formatted Markdown/LaTeX (`format_mode='formatted'|'markdown'|'latex'`).",
    ),
    "trocr-large-printed": DocModelSpec(
        key="trocr-large-printed",
        task="ocr",
        tasks=("ocr",),
        display_name="Microsoft TrOCR Large Printed (Printed Line/Crop OCR)",
        family="trocr",
        backend="trocr",
        repo_id="microsoft/trocr-large-printed",
        license="MIT",
        gated=False,
        recommended_gpu="T4",
        min_gpu="T4",
        capabilities=("ocr", "printed_text", "line_ocr"),
        input_formats=("png", "jpg", "jpeg", "webp", "bmp", "tiff", "pdf"),
        languages=("en",),
        notes="Transformer encoder-decoder OCR specialized for printed text lines and crisp cropped document regions.",
    ),
    "trocr-large-handwritten": DocModelSpec(
        key="trocr-large-handwritten",
        task="ocr",
        tasks=("ocr",),
        display_name="Microsoft TrOCR Large Handwritten (Handwriting Recognition OCR)",
        family="trocr",
        backend="trocr",
        repo_id="microsoft/trocr-large-handwritten",
        license="MIT",
        gated=False,
        recommended_gpu="T4",
        min_gpu="T4",
        capabilities=("ocr", "handwriting", "line_ocr"),
        input_formats=("png", "jpg", "jpeg", "webp", "bmp", "tiff", "pdf"),
        languages=("en",),
        notes="Transformer encoder-decoder OCR specialized for handwritten notes, forms, and cursive text lines.",
    ),
    "easyocr": DocModelSpec(
        key="easyocr",
        task="ocr",
        tasks=("ocr",),
        display_name="EasyOCR (80+ Languages Bounding-Box OCR with Confidences)",
        family="easyocr",
        backend="easyocr",
        repo_id="JaidedAI/EasyOCR",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="T4",
        min_gpu="T4",
        capabilities=("ocr", "bounding_boxes", "confidence_scores", "multilingual", "scene_text"),
        input_formats=("png", "jpg", "jpeg", "webp", "bmp", "tiff", "pdf"),
        languages=("en", "zh", "ch_sim", "ch_tra", "ja", "ko", "fr", "de", "es", "ru", "ar", "80+ languages"),
        notes="Multi-language PyTorch bounding-box OCR returning detected text, polygon coordinates, and per-box confidence scores (Python 3.13 compatible).",
    ),
    "custom-vlm-ocr": DocModelSpec(
        key="custom-vlm-ocr",
        task="ocr",
        tasks=("ocr", "extract"),
        display_name="Custom Hugging Face Vision-Language OCR / Extraction Model",
        family="custom",
        backend="custom_vlm",
        repo_id="",
        license="varies",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("ocr", "extract", "custom_repo", "custom_prompt", "structured_json"),
        input_formats=("png", "jpg", "jpeg", "webp", "bmp", "tiff", "pdf"),
        languages=("varies",),
        notes="Load any Hugging Face Image-Text-to-Text Vision-Language repo via `model_id` for OCR or structured JSON extraction.",
    ),
    # =========================================================================
    # Demo / Offline Smoke-Test Preset
    # =========================================================================
    "demo": DocModelSpec(
        key="demo",
        task="all",
        tasks=("parse", "ocr", "extract"),
        display_name="Built-in Zero-Weight Demo (No GPU / Instant Smoke Test)",
        family="demo",
        backend="demo",
        repo_id="builtin/demo",
        license="MIT",
        gated=False,
        recommended_gpu="CPU",
        min_gpu="CPU",
        capabilities=("parse", "ocr", "extract", "smoke_test"),
        input_formats=("pdf", "docx", "pptx", "html", "png", "jpg", "txt"),
        languages=("en", "zh"),
        notes="Zero-download smoke test for verifying Colab connectivity and parse/OCR/extract file roundtrip.",
    ),
}

MODEL_ALIASES: Dict[str, str] = {
    "docling-v2": "docling",
    "ibm-docling": "docling",
    "marker-pdf": "marker",
    "marker-v2": "marker",
    "mineru-v4": "mineru",
    "magic-pdf": "mineru",
    "pymupdf": "pymupdf4llm",
    "fitz": "pymupdf4llm",
    "qwen-vl": "qwen2.5-vl-3b",
    "qwen2.5-vl": "qwen2.5-vl-3b",
    "qwen-vl-3b": "qwen2.5-vl-3b",
    "qwen25-vl-3b": "qwen2.5-vl-3b",
    "qwen-vl-7b": "qwen2.5-vl-7b",
    "qwen25-vl-7b": "qwen2.5-vl-7b",
    "got": "got-ocr-2.0",
    "got-ocr": "got-ocr-2.0",
    "got-ocr2": "got-ocr-2.0",
    "got-ocr-2": "got-ocr-2.0",
    "trocr": "trocr-large-printed",
    "trocr-printed": "trocr-large-printed",
    "trocr-handwritten": "trocr-large-handwritten",
    "easy-ocr": "easyocr",
    "custom": "custom-vlm-ocr",
    "custom-ocr": "custom-vlm-ocr",
    "custom-vlm": "custom-vlm-ocr",
}


def normalize_doc_model(model: Optional[str], *, expected_task: Optional[str] = None) -> str:
    if not model or not str(model).strip():
        if expected_task == "parse":
            return DEFAULT_PARSE_MODEL
        if expected_task == "extract":
            return DEFAULT_EXTRACT_MODEL
        return DEFAULT_OCR_MODEL

    raw = str(model).strip().lower()
    key = MODEL_ALIASES.get(raw, raw)
    if key not in DOC_MODELS:
        valid = ", ".join(sorted(DOC_MODELS.keys()))
        raise ValueError(f"Unsupported doc/OCR model '{model}'. Valid presets: {valid}")
    spec = DOC_MODELS[key]
    if expected_task and expected_task not in spec.tasks:
        valid_task = ", ".join(sorted(k for k, v in DOC_MODELS.items() if expected_task in v.tasks))
        raise ValueError(
            f"Model '{key}' supports tasks {spec.tasks}, not '{expected_task}'. Valid {expected_task} presets: {valid_task}"
        )
    return key


def list_models_payload(task: Optional[str] = None) -> List[Dict[str, Any]]:
    t = (task or "all").strip().lower()
    rows: List[Dict[str, Any]] = []
    for spec in DOC_MODELS.values():
        if t not in {"all", ""} and t not in spec.tasks:
            continue
        rows.append(asdict(spec))
    return rows
