"""Remote GPU worker uploaded to Google Colab for Colab Doc & OCR Studio.

Supports mainstream open-source document & OCR models across all 3 core modalities:
1. Full Document Parsing (`parse`): IBM Docling v2, Marker v2 (`marker-pdf`), MinerU v4 (`mineru`), PyMuPDF4LLM.
2. Vision-Language & High-Precision OCR (`ocr`): Qwen2.5-VL 3B/7B (auto bnb-4bit on <=26GB GPUs),
   GOT-OCR 2.0 HF (plain & formatted Markdown/LaTeX), TrOCR Large Printed/Handwritten,
   EasyOCR (bounding boxes + confidences), Custom HF Vision-Language OCR.
3. Structured JSON Extraction (`extract`): Qwen2.5-VL 3B/7B or Custom HF VLM with schema/instruction-guided JSON extraction.

Designed to be completely self-contained (zero package imports from local machine).
"""

from __future__ import annotations

import builtins
import gc
import html as html_lib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

RESULT_SENTINEL = "__COLAB_DOC_OCR_STUDIO_RESULT_JSON__:"
INLINE_TEXT_MAX_CHARS = 24000
MAX_TABLES_PREVIEW = 10
MAX_VLM_IMAGE_EDGE = 2048

BASE_DOC_PIP_DEPS = [
    "transformers>=4.57.3,<5.0.0",
    "accelerate>=1.3.0",
    "huggingface-hub>=0.34.0,<1.0",
    "hf_xet>=1.0.0",
    "pillow>=10.0.0",
    "pypdfium2>=4.30.0",
    "sentencepiece>=0.2.0",
    "protobuf>=4.25.0",
]

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    # Parse
    "docling": {"task": "parse", "backend": "docling", "repo_id": "ds4sd/docling-models"},
    "marker": {"task": "parse", "backend": "marker", "repo_id": "datalab-to/marker"},
    "mineru": {"task": "parse", "backend": "mineru", "repo_id": "opendatalab/MinerU"},
    "pymupdf4llm": {"task": "parse", "backend": "pymupdf4llm", "repo_id": "pymupdf/pymupdf4llm"},
    # OCR & Extract
    "qwen2.5-vl-3b": {
        "task": "ocr",
        "backend": "qwen_vl",
        "repo_id": "Qwen/Qwen2.5-VL-3B-Instruct",
        "heavy": False,
    },
    "qwen2.5-vl-7b": {
        "task": "ocr",
        "backend": "qwen_vl",
        "repo_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "heavy": True,
    },
    "got-ocr-2.0": {
        "task": "ocr",
        "backend": "got_ocr",
        "repo_id": "stepfun-ai/GOT-OCR-2.0-hf",
    },
    "trocr-large-printed": {
        "task": "ocr",
        "backend": "trocr",
        "repo_id": "microsoft/trocr-large-printed",
    },
    "trocr-large-handwritten": {
        "task": "ocr",
        "backend": "trocr",
        "repo_id": "microsoft/trocr-large-handwritten",
    },
    "easyocr": {
        "task": "ocr",
        "backend": "easyocr",
        "repo_id": "JaidedAI/EasyOCR",
    },
    "custom-vlm-ocr": {
        "task": "ocr",
        "backend": "custom_vlm",
        "repo_id": "",
    },
    # Demo
    "demo": {"task": "all", "backend": "demo", "repo_id": "builtin/demo"},
}

EASYOCR_LANG_MAP: Dict[str, str] = {
    "zh": "ch_sim",
    "zh-cn": "ch_sim",
    "zh_cn": "ch_sim",
    "zh-hans": "ch_sim",
    "chinese": "ch_sim",
    "cn": "ch_sim",
    "zh-tw": "ch_tra",
    "zh_tw": "ch_tra",
    "zh-hk": "ch_tra",
    "zh-hant": "ch_tra",
    "en": "en",
    "en-us": "en",
    "en-gb": "en",
    "english": "en",
    "ja": "ja",
    "jp": "ja",
    "japanese": "ja",
    "ko": "ko",
    "kr": "ko",
    "korean": "ko",
    "fr": "fr",
    "de": "de",
    "es": "es",
    "it": "it",
    "pt": "pt",
    "ru": "ru",
    "ar": "ar",
    "hi": "hi",
    "vi": "vi",
    "th": "th",
}


class _Heartbeat:
    def __init__(self, label: str, interval_sec: float = 20.0) -> None:
        self.label = label
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0 = 0.0

    def __enter__(self) -> "_Heartbeat":
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval_sec):
            print(f"[doc-worker] {self.label} in progress... ({int(time.time() - self._t0)}s)", flush=True)

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)


def _get_cache() -> Dict[str, Any]:
    cache = getattr(builtins, "__colab_doc_ocr_studio_cache__", None)
    if cache is None:
        cache = {}
        setattr(builtins, "__colab_doc_ocr_studio_cache__", cache)
    return cache


def clear_model_cache() -> None:
    cache = _get_cache()
    cache.clear()
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _snapshot_core_versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for pkg in (
        "torch",
        "torchaudio",
        "torchvision",
        "transformers",
        "accelerate",
        "huggingface_hub",
        "tokenizers",
        "safetensors",
    ):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except Exception:
            out[pkg] = None
    return out


def _purge_modules(prefixes: Tuple[str, ...]) -> None:
    for name in list(sys.modules.keys()):
        if any(name == p or name.startswith(p + ".") for p in prefixes):
            sys.modules.pop(name, None)
    importlib.invalidate_caches()


def _pip_install(packages: List[str], *, no_deps: bool = False, keep_core: bool = True) -> None:
    before = _snapshot_core_versions()
    uv_bin = shutil.which("uv")
    constraints_path: Optional[str] = None
    extra_flags: List[str] = []
    if no_deps:
        extra_flags.append("--no-deps")
    elif keep_core:
        lines: List[str] = []
        for core_pkg in ("torch", "torchaudio", "torchvision"):
            if before.get(core_pkg):
                lines.append(f"{core_pkg}=={before[core_pkg]}")
        lines.append("transformers>=4.57.3,<5.0.0")
        lines.append("huggingface-hub>=0.34.0,<1.0")
        if lines:
            fd, constraints_path = tempfile.mkstemp(prefix="doc_constraints_", suffix=".txt")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            extra_flags.extend(["-c", constraints_path])

    print(f"[doc-worker] Installing packages: {' '.join(packages)}{' (--no-deps)' if no_deps else ''}", flush=True)
    try:
        with _Heartbeat("installing packages", interval_sec=15.0):
            if uv_bin:
                cmd = [uv_bin, "pip", "install", "--python", sys.executable, "--quiet"] + extra_flags + packages
            else:
                cmd = [sys.executable, "-m", "pip", "install", "-q"] + extra_flags + packages
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 and constraints_path and not no_deps:
                plain_cmd = (
                    [uv_bin, "pip", "install", "--python", sys.executable, "--quiet"] + packages
                    if uv_bin
                    else [sys.executable, "-m", "pip", "install", "-q"] + packages
                )
                proc = subprocess.run(plain_cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 and uv_bin:
                pip_cmd = [sys.executable, "-m", "pip", "install", "-q"] + (["--no-deps"] if no_deps else []) + packages
                proc = subprocess.run(pip_cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Package installation failed:\n{proc.stderr[-1500:]}")
    finally:
        if constraints_path:
            try:
                os.unlink(constraints_path)
            except OSError:
                pass

    importlib.invalidate_caches()
    after = _snapshot_core_versions()
    changed = [k for k in ("transformers", "accelerate", "huggingface_hub") if before.get(k) != after.get(k)]
    if changed:
        print(f"[doc-worker] Core packages updated ({', '.join(changed)}); refreshing in-process modules...", flush=True)
        # Never purge Rust PyO3 extensions (safetensors, tokenizers) as PyO3 cannot re-init in-process
        _purge_modules(("transformers", "accelerate", "huggingface_hub", "peft"))


def _parse_ver(ver_str: str) -> Tuple[int, ...]:
    out: List[int] = []
    for part in ver_str.split(".")[:3]:
        digits = "".join(c for c in part if c.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def _ensure_base_deps(*, need_bnb: bool = False) -> None:
    state = getattr(builtins, "__colab_doc_deps_state__", None)
    if state is None:
        state = {"base": False, "bnb": False}
        setattr(builtins, "__colab_doc_deps_state__", state)

    if not state["base"]:
        missing = any(
            importlib.util.find_spec(pkg) is None
            for pkg in ("transformers", "accelerate", "PIL", "pypdfium2", "sentencepiece")
        )
        if not missing:
            try:
                tf_ver = _parse_ver(importlib.metadata.version("transformers"))
                if tf_ver < (4, 57, 3) or tf_ver >= (5, 0, 0):
                    missing = True
            except Exception:
                pass
        if missing:
            _pip_install(BASE_DOC_PIP_DEPS, keep_core=True)
            _purge_modules(("transformers", "accelerate", "huggingface_hub", "sentencepiece"))
        state["base"] = True

    if need_bnb and not state["bnb"]:
        if importlib.util.find_spec("bitsandbytes") is None:
            _pip_install(["bitsandbytes>=0.45.0"])
            _purge_modules(("bitsandbytes", "transformers"))
        state["bnb"] = True


def _prune_orphaned_hf_blobs(hub_dir: Path) -> None:
    """Reclaim unreferenced blobs in huggingface_hub >= 1.x shared hub/blobs/ cache."""
    shared_blobs = hub_dir / "blobs"
    if not shared_blobs.is_dir():
        return
    referenced: set[str] = set()
    for repo_dir in hub_dir.glob("models--*"):
        if not repo_dir.is_dir():
            continue
        for root, _dirs, files in os.walk(repo_dir):
            for fn in files:
                p = os.path.join(root, fn)
                try:
                    if os.path.islink(p):
                        referenced.add(os.path.realpath(p))
                except Exception:
                    continue
    for root, _dirs, files in os.walk(shared_blobs):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                if os.path.realpath(fp) not in referenced:
                    os.unlink(fp)
            except Exception:
                continue


def _ensure_disk_headroom(min_free_gb: float = 35.0, keep_substr: str = "") -> None:
    target = "/content" if os.path.isdir("/content") else "."
    try:
        free_gb = shutil.disk_usage(target).free / (1024**3)
    except Exception:
        return
    if free_gb >= min_free_gb:
        return
    hub_dir = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
    if not hub_dir.is_dir():
        return
    candidates = [
        p for p in hub_dir.glob("models--*")
        if not (keep_substr and keep_substr.lower() in p.name.lower())
    ]
    candidates.sort(key=lambda p: p.stat().st_mtime)
    for victim in candidates:
        try:
            print(f"[doc-worker] Low disk ({free_gb:.1f} GB < {min_free_gb:.0f} GB); pruning {victim}", flush=True)
            shutil.rmtree(victim, ignore_errors=True)
            _prune_orphaned_hf_blobs(hub_dir)
            free_gb = shutil.disk_usage(target).free / (1024**3)
            if free_gb >= min_free_gb:
                break
        except Exception:
            continue
    if free_gb < min_free_gb:
        _prune_orphaned_hf_blobs(hub_dir)
        xet_dir = hub_dir.parent / "xet"
        if xet_dir.is_dir():
            shutil.rmtree(xet_dir, ignore_errors=True)


def probe_runtime() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "cwd": os.getcwd(),
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "gpu_cc": None,
        "bf16_supported": False,
        "system_ram_gb": None,
        "disk_free_gb": None,
        "cached_models": list(_get_cache().keys()),
        "installed_backends": {
            "docling": importlib.util.find_spec("docling") is not None,
            "marker": importlib.util.find_spec("marker") is not None,
            "mineru": bool(shutil.which("mineru-kit") or shutil.which("mineru") or importlib.util.find_spec("mineru")),
            "pymupdf": importlib.util.find_spec("pymupdf") is not None or importlib.util.find_spec("fitz") is not None,
            "pypdfium2": importlib.util.find_spec("pypdfium2") is not None,
            "easyocr": importlib.util.find_spec("easyocr") is not None,
            "transformers": importlib.util.find_spec("transformers") is not None,
        },
    }
    try:
        du = shutil.disk_usage("/content" if os.path.exists("/content") else ".")
        info["disk_free_gb"] = round(du.free / (1024**3), 2)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    info["system_ram_gb"] = round(int(line.split()[1]) / (1024**2), 2)
                    break
    except Exception:
        pass
    try:
        import torch  # type: ignore

        info["torch_version"] = getattr(torch, "__version__", None)
        if torch.cuda.is_available():
            info["cuda_available"] = True
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
            info["gpu_cc"] = f"{props.major}.{props.minor}"
            info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    except Exception:
        pass
    return info


def _resolve_dtype(dtype_arg: str, rt: Dict[str, Any]):
    import torch  # type: ignore

    choice = (dtype_arg or "auto").strip().lower()
    if choice == "bfloat16":
        return torch.bfloat16, "bfloat16"
    if choice == "float16":
        return torch.float16, "float16"
    if choice == "float32":
        return torch.float32, "float32"
    if not rt.get("cuda_available"):
        return torch.float32, "float32"
    if rt.get("bf16_supported"):
        return torch.bfloat16, "bfloat16"
    return torch.float16, "float16"


def _filter_kwargs(fn: Any, candidate: Dict[str, Any]) -> Dict[str, Any]:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return {k: v for k, v in candidate.items() if v is not None}
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in candidate.items() if k in allowed and v is not None}


def _truncate_inline(text: str, limit: int = INLINE_TEXT_MAX_CHARS) -> Tuple[str, bool, int]:
    full_len = len(text)
    if full_len <= limit:
        return text, False, full_len
    return text[:limit] + f"\n\n... [truncated; full output ({full_len} chars) saved to output_path]", True, full_len


def _parse_page_indices(pages_spec: Optional[str], total_pages: int) -> List[int]:
    """Parse 1-based page string like '1-5' or '1,3,5-7' into sorted unique 0-based indices."""
    if total_pages <= 0:
        return []
    if not pages_spec or not str(pages_spec).strip() or str(pages_spec).strip().lower() == "all":
        return list(range(total_pages))
    selected: set[int] = set()
    for part in str(pages_spec).split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo = int(lo_s.strip()) if lo_s.strip() else 1
            hi = int(hi_s.strip()) if hi_s.strip() else total_pages
            if hi < lo:
                lo, hi = hi, lo
            for p in range(max(1, lo), min(total_pages, hi) + 1):
                selected.add(p - 1)
        else:
            p = int(tok)
            if 1 <= p <= total_pages:
                selected.add(p - 1)
    if not selected:
        raise ValueError(f"Page range '{pages_spec}' matched no pages in document with {total_pages} page(s).")
    return sorted(selected)


def _slice_pdf_if_needed(file_path: str, pages_spec: Optional[str]) -> Tuple[str, Optional[int], Optional[str]]:
    """If file_path is a PDF and pages_spec is set, slice into a temp PDF so all backends handle any page list uniformly.

    Returns (working_file_path, selected_page_count, temp_file_to_cleanup).
    """
    ext = Path(file_path).suffix.lower()
    if ext != ".pdf" or not pages_spec or not str(pages_spec).strip() or str(pages_spec).strip().lower() == "all":
        return file_path, None, None

    if importlib.util.find_spec("pymupdf") is None and importlib.util.find_spec("fitz") is None:
        _pip_install(["pymupdf>=1.24.0"])
    try:
        import pymupdf  # type: ignore
    except ImportError:
        import fitz as pymupdf  # type: ignore

    doc = pymupdf.open(file_path)
    try:
        total = len(doc)
        indices = _parse_page_indices(pages_spec, total)
        if indices == list(range(total)):
            return file_path, total, None
        sub = pymupdf.open()
        for idx in indices:
            sub.insert_pdf(doc, from_page=idx, to_page=idx)
        fd, tmp_pdf = tempfile.mkstemp(prefix="doc_slice_", suffix=".pdf")
        os.close(fd)
        sub.save(tmp_pdf)
        sub.close()
        return tmp_pdf, len(indices), tmp_pdf
    finally:
        doc.close()


def _extract_markdown_tables(markdown_text: str, max_tables: int = MAX_TABLES_PREVIEW) -> Tuple[int, List[str]]:
    """Extract Markdown pipe tables and HTML <table> blocks for structured table preview."""
    tables: List[str] = []
    # HTML tables
    for m in re.finditer(r"<table\b[^>]*>.*?</table>", markdown_text, flags=re.IGNORECASE | re.DOTALL):
        tables.append(m.group(0).strip())
    # Markdown pipe tables
    lines = markdown_text.splitlines()
    i = 0
    sep_re = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$")
    while i < len(lines) - 1:
        if "|" in lines[i] and sep_re.match(lines[i + 1]):
            block = [lines[i], lines[i + 1]]
            j = i + 2
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                block.append(lines[j])
                j += 1
            tables.append("\n".join(block).strip())
            i = j
        else:
            i += 1
    total = len(tables)
    preview = [t[:2000] for t in tables[:max_tables]]
    return total, preview


def _markdown_to_plain_text(md: str) -> str:
    txt = re.sub(r"```[a-zA-Z0-9_-]*\n?", "", md)
    txt = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", txt)
    txt = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", txt)
    txt = re.sub(r"^\s{0,3}#{1,6}\s+", "", txt, flags=re.MULTILINE)
    txt = re.sub(r"[*_`]+", "", txt)
    return txt.strip()


def _markdown_to_simple_html(md: str, title: str = "Parsed Document") -> str:
    body = html_lib.escape(md).replace("\n", "<br>\n")
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html_lib.escape(title)}</title></head><body><pre style='white-space:pre-wrap'>{body}</pre></body></html>\n"


def _zip_directory(src_dir: Path, zip_path: Path) -> Optional[str]:
    files = [p for p in src_dir.rglob("*") if p.is_file()]
    if not files:
        return None
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(zip_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(str(f), arcname=str(f.relative_to(src_dir)))
    return str(zip_path)


def _write_doc_output(
    output_path: str,
    output_format: str,
    *,
    markdown: str,
    plain_text: Optional[str] = None,
    html_text: Optional[str] = None,
    json_payload: Optional[Dict[str, Any]] = None,
) -> str:
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fmt = (output_format or "markdown").strip().lower()
    if fmt == "json":
        payload = json_payload if json_payload is not None else {"markdown": markdown, "text": plain_text or markdown}
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    elif fmt == "html":
        p.write_text(html_text if html_text is not None else _markdown_to_simple_html(markdown), encoding="utf-8")
    elif fmt == "txt":
        p.write_text((plain_text if plain_text is not None else _markdown_to_plain_text(markdown)) + "\n", encoding="utf-8")
    else:
        p.write_text(markdown.rstrip() + "\n", encoding="utf-8")
    return str(p)


def _normalize_easyocr_langs(languages: Optional[List[str]]) -> List[str]:
    if not languages:
        return ["en"]
    out: List[str] = []
    for raw in languages:
        tok = str(raw).strip().lower()
        if not tok:
            continue
        mapped = EASYOCR_LANG_MAP.get(tok, tok)
        if mapped not in out:
            out.append(mapped)
    return out or ["en"]


def _render_input_to_images(
    file_path: str,
    pages_spec: Optional[str] = None,
    dpi: int = 200,
    max_edge: Optional[int] = None,
) -> Tuple[List[Tuple[int, Any]], int]:
    """Load an image (single or multi-frame TIFF) or render selected pages of a PDF to RGB PIL Images.

    Returns ([(page_num_1based, pil_image), ...], total_pages).
    """
    from PIL import Image  # type: ignore

    eff_dpi = max(100, min(350, int(dpi or 200)))
    ext = Path(file_path).suffix.lower()
    results: List[Tuple[int, Any]] = []

    if ext == ".pdf":
        # Prefer pypdfium2 (lightweight & fast), fall back to pymupdf
        if importlib.util.find_spec("pypdfium2") is not None:
            import pypdfium2 as pdfium  # type: ignore

            pdf = pdfium.PdfDocument(file_path)
            try:
                total_pages = len(pdf)
                indices = _parse_page_indices(pages_spec, total_pages)
                scale = eff_dpi / 72.0
                for idx in indices:
                    page = pdf[idx]
                    bitmap = page.render(scale=scale)
                    pil_img = bitmap.to_pil().convert("RGB")
                    if max_edge and max(pil_img.size) > max_edge:
                        pil_img.thumbnail((max_edge, max_edge))
                    results.append((idx + 1, pil_img))
            finally:
                pdf.close()
            return results, total_pages

        if importlib.util.find_spec("pymupdf") is None and importlib.util.find_spec("fitz") is None:
            _pip_install(["pypdfium2>=4.30.0"])
            import pypdfium2 as pdfium  # type: ignore

            pdf = pdfium.PdfDocument(file_path)
            try:
                total_pages = len(pdf)
                indices = _parse_page_indices(pages_spec, total_pages)
                scale = eff_dpi / 72.0
                for idx in indices:
                    bitmap = pdf[idx].render(scale=scale)
                    pil_img = bitmap.to_pil().convert("RGB")
                    if max_edge and max(pil_img.size) > max_edge:
                        pil_img.thumbnail((max_edge, max_edge))
                    results.append((idx + 1, pil_img))
            finally:
                pdf.close()
            return results, total_pages

        try:
            import pymupdf  # type: ignore
        except ImportError:
            import fitz as pymupdf  # type: ignore

        doc = pymupdf.open(file_path)
        try:
            total_pages = len(doc)
            indices = _parse_page_indices(pages_spec, total_pages)
            for idx in indices:
                pix = doc[idx].get_pixmap(dpi=eff_dpi)
                mode = "RGB" if pix.n < 4 else "RGBA"
                pil_img = Image.frombytes(mode, (pix.width, pix.height), pix.samples).convert("RGB")
                if max_edge and max(pil_img.size) > max_edge:
                    pil_img.thumbnail((max_edge, max_edge))
                results.append((idx + 1, pil_img))
        finally:
            doc.close()
        return results, total_pages

    # Standard image (including multi-frame TIFF)
    with Image.open(file_path) as im:
        n_frames = int(getattr(im, "n_frames", 1) or 1)
        indices = _parse_page_indices(pages_spec, n_frames)
        for idx in indices:
            if n_frames > 1:
                im.seek(idx)
            frame = im.convert("RGB").copy()
            if max_edge and max(frame.size) > max_edge:
                frame.thumbnail((max_edge, max_edge))
            results.append((idx + 1, frame))
    return results, n_frames


def _parse_json_from_vlm(raw_text: str) -> Tuple[Any, bool, Optional[str]]:
    """Extract and parse a JSON object/array from VLM output cleanly."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    candidates = [cleaned]
    # Also try slicing from first '{' or '[' to matching last '}' or ']'
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        lo = cleaned.find(open_ch)
        hi = cleaned.rfind(close_ch)
        if lo != -1 and hi > lo:
            sub = cleaned[lo : hi + 1]
            if sub not in candidates:
                candidates.append(sub)

    last_err = ""
    for cand in candidates:
        try:
            return json.loads(cand), True, None
        except json.JSONDecodeError as exc:
            last_err = str(exc)
            # Retry after stripping trailing commas before '}' or ']'
            fixed = re.sub(r",\s*([}\]])", r"\1", cand)
            try:
                return json.loads(fixed), True, None
            except json.JSONDecodeError:
                continue
    return {"raw_text": raw_text, "parse_error": last_err or "Could not parse JSON from model output."}, False, last_err


def _demo_value_for_schema(schema: Any, key_name: str = "field") -> Any:
    if not isinstance(schema, dict):
        return f"demo_{key_name}"
    if "properties" in schema and isinstance(schema["properties"], dict):
        return {k: _demo_value_for_schema(v, k) for k, v in schema["properties"].items()}
    t = str(schema.get("type") or "").lower()
    if t == "string":
        return f"demo_{key_name}"
    if t == "integer":
        return 1
    if t == "number":
        return 42.5
    if t == "boolean":
        return True
    if t == "array":
        item_schema = schema.get("items")
        return [_demo_value_for_schema(item_schema, f"{key_name}_item")] if item_schema else ["demo_item"]
    if t == "object":
        return {}
    # Blueprint dict like {"invoice_number": "string", "total": "number"}
    out: Dict[str, Any] = {}
    for k, v in schema.items():
        if isinstance(v, dict):
            out[k] = _demo_value_for_schema(v, k)
        elif isinstance(v, list):
            out[k] = [f"demo_{k}_1"]
        else:
            vs = str(v).lower()
            if "num" in vs or "float" in vs or "amount" in vs:
                out[k] = 125.50
            elif "int" in vs or "count" in vs:
                out[k] = 2
            elif "bool" in vs:
                out[k] = True
            else:
                out[k] = f"demo_{k}"
    return out


# =============================================================================
# Task 1: Full Document Parsing Backends
# =============================================================================
def _run_parse(job: Dict[str, Any], rt: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    model_key = str(job.get("model") or "docling")
    spec = MODEL_SPECS[model_key]
    params = dict(job.get("params") or {})
    file_path = str(job["file_path"])
    output_path = str(job["output_path"])
    output_format = str(params.get("output_format") or "markdown").lower()
    pages_spec = params.get("pages")
    ocr_enabled = bool(params.get("ocr_enabled", True))
    extract_tables = bool(params.get("extract_tables", True))
    extract_images = bool(params.get("extract_images", False))
    languages = params.get("languages")
    extra = params.get("extra_params") if isinstance(params.get("extra_params"), dict) else {}
    reload_model = bool(job.get("reload_model", False))

    if spec["backend"] == "demo":
        fname = os.path.basename(file_path)
        sample_table = "| Item | Quantity | Amount |\n| --- | --- | --- |\n| Demo Parse Entry | 1 | $99.00 |"
        md = (
            f"# [DEMO PARSE] {fname}\n\n"
            f"Simulated full document parse for `{fname}` (pages={pages_spec or 'all'}, "
            f"ocr_enabled={ocr_enabled}, extract_tables={extract_tables}).\n\n"
            f"## Extracted Table\n\n{sample_table}\n"
        )
        out_file = _write_doc_output(
            output_path,
            output_format,
            markdown=md,
            json_payload={
                "model": "demo",
                "file": fname,
                "page_count": 1,
                "table_count": 1,
                "tables": [sample_table],
                "markdown": md,
            },
        )
        md_preview, truncated, full_chars = _truncate_inline(md)
        return {
            "ok": True,
            "model": "demo",
            "markdown": md_preview,
            "text": md_preview,
            "truncated": truncated,
            "full_char_count": full_chars,
            "page_count": 1,
            "table_count": 1,
            "tables": [sample_table],
            "output_path": out_file,
            "extracted_images_archive": None,
            "cache_hit": True,
            "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt,
            "metadata": {"backend": "demo", "pages": pages_spec or "all"},
        }

    backend = spec["backend"]
    _ensure_disk_headroom(min_free_gb=30.0)

    work_file, sliced_page_count, tmp_slice_pdf = _slice_pdf_if_needed(file_path, pages_spec)
    tmp_img_dir = Path(tempfile.mkdtemp(prefix="doc_imgs_"))
    extracted_images_archive: Optional[str] = None

    cache = _get_cache()
    meta: Dict[str, Any] = {"backend": backend, "repo_id": spec["repo_id"], "pages": pages_spec or "all"}
    markdown = ""
    plain_text: Optional[str] = None
    html_text: Optional[str] = None
    json_payload: Optional[Dict[str, Any]] = None
    page_count: Optional[int] = sliced_page_count
    table_count = 0
    tables_preview: List[str] = []
    cache_hit = False

    try:
        if backend == "docling":
            if importlib.util.find_spec("docling") is None:
                _pip_install(["docling>=2.0.0"], keep_core=True)
            from docling.datamodel.base_models import InputFormat  # type: ignore
            from docling.datamodel.pipeline_options import PdfPipelineOptions  # type: ignore
            from docling.document_converter import DocumentConverter, PdfFormatOption  # type: ignore

            langs_key = ",".join(str(x) for x in (languages or []))
            cache_key = f"parse|docling|{ocr_enabled}|{extract_tables}|{extract_images}|{langs_key}"
            cache_hit = (not reload_model) and (cache_key in cache)
            if not cache_hit:
                clear_model_cache()
                with _Heartbeat("initializing Docling DocumentConverter"):
                    pipe_opts = PdfPipelineOptions(
                        do_ocr=ocr_enabled,
                        do_table_structure=extract_tables,
                        generate_picture_images=extract_images,
                    )
                    if extract_images and hasattr(pipe_opts, "images_scale"):
                        pipe_opts.images_scale = float(extra.get("images_scale", 2.0))
                    if ocr_enabled and languages:
                        mapped_langs = _normalize_easyocr_langs(languages)
                        if hasattr(pipe_opts, "ocr_options") and hasattr(pipe_opts.ocr_options, "lang"):
                            try:
                                pipe_opts.ocr_options.lang = mapped_langs
                            except Exception:
                                pass
                    converter = DocumentConverter(
                        format_options={
                            InputFormat.PDF: PdfFormatOption(pipeline_options=pipe_opts),
                        }
                    )
                    cache[cache_key] = converter
            else:
                converter = cache[cache_key]

            with _Heartbeat("parsing document with Docling"):
                conv_res = converter.convert(work_file)
            doc = conv_res.document

            markdown = doc.export_to_markdown()
            if hasattr(doc, "export_to_html"):
                try:
                    html_text = doc.export_to_html()
                except Exception:
                    html_text = None
            if hasattr(doc, "export_to_text"):
                try:
                    plain_text = doc.export_to_text()
                except Exception:
                    plain_text = None
            if hasattr(doc, "export_to_dict"):
                try:
                    json_payload = doc.export_to_dict()
                except Exception:
                    json_payload = None

            doc_pages = getattr(doc, "pages", None)
            if doc_pages is not None:
                page_count = len(doc_pages)

            doc_tables = list(getattr(doc, "tables", None) or [])
            table_count = len(doc_tables)
            if extract_tables and doc_tables:
                for tbl in doc_tables[:MAX_TABLES_PREVIEW]:
                    try:
                        tables_preview.append(tbl.export_to_markdown(doc=doc)[:2000])
                    except Exception:
                        try:
                            tables_preview.append(tbl.export_to_markdown()[:2000])
                        except Exception:
                            pass
            elif extract_tables:
                table_count, tables_preview = _extract_markdown_tables(markdown)

            if extract_images:
                pics = list(getattr(doc, "pictures", None) or [])
                for idx, pic in enumerate(pics, 1):
                    try:
                        img = pic.get_image(doc)
                        if img is not None:
                            img.save(str(tmp_img_dir / f"figure_{idx:03d}.png"))
                    except Exception:
                        continue

        elif backend == "marker":
            if importlib.util.find_spec("marker") is None:
                _pip_install(["marker-pdf>=1.6.0"], keep_core=True)
            from marker.config.parser import ConfigParser  # type: ignore
            from marker.converters.pdf import PdfConverter  # type: ignore
            from marker.models import create_model_dict  # type: ignore
            from marker.output import text_from_rendered  # type: ignore

            cache_key = "parse|marker|artifact_dict"
            cache_hit = (not reload_model) and (cache_key in cache)
            if cache_hit:
                artifact_dict = cache[cache_key]
            else:
                clear_model_cache()
                with _Heartbeat("loading Marker v2 models"):
                    artifact_dict = create_model_dict()
                    cache[cache_key] = artifact_dict

            marker_fmt = output_format if output_format in {"markdown", "json", "html"} else "markdown"
            has_docker = bool(shutil.which("docker"))
            default_mode = "no_ocr" if not ocr_enabled else ("balanced" if has_docker else "fast")
            requested_mode = str(extra.get("mode") or default_mode)

            def _run_marker_once(mode_val: str):
                cfg: Dict[str, Any] = {
                    "output_format": marker_fmt,
                    "disable_image_extraction": not extract_images,
                }
                if not ocr_enabled:
                    cfg["disable_ocr"] = True
                if mode_val:
                    cfg["mode"] = mode_val
                if extra.get("force_ocr"):
                    cfg["force_ocr"] = True
                for k, v in extra.items():
                    if k not in cfg:
                        cfg[k] = v
                cp = ConfigParser(cfg)
                conv_kw: Dict[str, Any] = {
                    "config": cp.generate_config_dict(),
                    "artifact_dict": artifact_dict,
                    "processor_list": cp.get_processors(),
                    "renderer": cp.get_renderer(),
                }
                if hasattr(cp, "get_llm_service"):
                    conv_kw["llm_service"] = cp.get_llm_service()
                converter = PdfConverter(**_filter_kwargs(PdfConverter.__init__, conv_kw))
                return converter(work_file)

            with _Heartbeat(f"parsing document with Marker ({requested_mode})"):
                try:
                    rendered = _run_marker_once(requested_mode)
                except Exception as exc:
                    if requested_mode not in {"fast", "no_ocr"}:
                        print(f"[doc-worker] Marker mode '{requested_mode}' failed ({exc}); retrying with 'fast'...", flush=True)
                        requested_mode = "fast"
                        rendered = _run_marker_once("fast")
                    else:
                        raise

            text_out, _ext_label, images = text_from_rendered(rendered)
            if marker_fmt == "json":
                try:
                    json_payload = json.loads(text_out) if isinstance(text_out, str) else text_out
                except Exception:
                    json_payload = {"raw": text_out}
                markdown = text_out if isinstance(text_out, str) else json.dumps(text_out, ensure_ascii=False, indent=2)
            elif marker_fmt == "html":
                html_text = str(text_out)
                markdown = html_text
            else:
                markdown = str(text_out)

            if hasattr(rendered, "metadata") and isinstance(rendered.metadata, dict):
                page_stats = rendered.metadata.get("page_stats")
                if isinstance(page_stats, list) and page_stats:
                    page_count = len(page_stats)
                meta["marker_mode"] = requested_mode

            if extract_tables:
                table_count, tables_preview = _extract_markdown_tables(markdown)

            if extract_images and isinstance(images, dict):
                for img_name, pil_im in images.items():
                    try:
                        safe_img = os.path.basename(str(img_name)) or "image.png"
                        if not os.path.splitext(safe_img)[1]:
                            safe_img += ".png"
                        pil_im.save(str(tmp_img_dir / safe_img))
                    except Exception:
                        continue

        elif backend == "mineru":
            mineru_kit_bin = shutil.which("mineru-kit")
            mineru_bin = shutil.which("mineru")
            if not mineru_kit_bin and not mineru_bin:
                # Base mineru 4.x includes ONNX + llama.cpp without clobbering Colab torch/transformers<5
                _pip_install(["mineru>=4.0.0,<5.0.0"], keep_core=True)
                mineru_kit_bin = shutil.which("mineru-kit") or str(Path(sys.executable).parent / "mineru-kit")
                mineru_bin = shutil.which("mineru") or str(Path(sys.executable).parent / "mineru")
                if not os.path.isfile(mineru_kit_bin):
                    mineru_kit_bin = None
                if not os.path.isfile(mineru_bin):
                    mineru_bin = None

            tier = str(extra.get("tier") or "flash")
            tmp_mineru_dir = Path(tempfile.mkdtemp(prefix="mineru_out_"))
            try:
                out_md_target = tmp_mineru_dir / "parsed.md"
                if mineru_kit_bin:
                    cmd = [mineru_kit_bin, "parse", work_file, "-o", str(out_md_target), "--tier", tier]
                    meta["mineru_cli"] = "mineru-kit"
                    meta["tier"] = tier
                elif mineru_bin:
                    cmd = [mineru_bin, "-p", work_file, "-o", str(tmp_mineru_dir)]
                    meta["mineru_cli"] = "mineru"
                else:
                    raise RuntimeError("Neither `mineru-kit` nor `mineru` CLI found after installing `mineru`.")

                with _Heartbeat(f"parsing document with MinerU ({tier})"):
                    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if (
                    proc.returncode != 0
                    and mineru_kit_bin
                    and tier != "flash"
                    and "PPDocLayoutV2Config" in (proc.stderr or "") + (proc.stdout or "")
                ):
                    tier = "flash"
                    meta["tier"] = "flash"
                    cmd = [mineru_kit_bin, "parse", work_file, "-o", str(out_md_target), "--tier", "flash"]
                    with _Heartbeat("retrying MinerU with flash tier"):
                        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"MinerU CLI failed (exit {proc.returncode}): {(proc.stderr or proc.stdout)[-1500:]}"
                    )

                if out_md_target.is_file():
                    markdown = out_md_target.read_text(encoding="utf-8", errors="replace")
                else:
                    md_files = sorted(tmp_mineru_dir.rglob("*.md"))
                    if not md_files:
                        raise RuntimeError(f"MinerU completed but produced no Markdown output in {tmp_mineru_dir}")
                    markdown = "\n\n".join(f.read_text(encoding="utf-8", errors="replace") for f in md_files)

                json_files = sorted(tmp_mineru_dir.rglob("*.json"))
                if json_files:
                    try:
                        json_payload = json.loads(json_files[0].read_text(encoding="utf-8", errors="replace"))
                    except Exception:
                        json_payload = None

                if extract_images:
                    for img_p in tmp_mineru_dir.rglob("*"):
                        if img_p.is_file() and img_p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                            shutil.copy2(str(img_p), str(tmp_img_dir / img_p.name))
            finally:
                shutil.rmtree(tmp_mineru_dir, ignore_errors=True)

            if extract_tables:
                table_count, tables_preview = _extract_markdown_tables(markdown)

        elif backend == "pymupdf4llm":
            if importlib.util.find_spec("pymupdf") is None and importlib.util.find_spec("fitz") is None:
                _pip_install(["pymupdf>=1.24.0", "pymupdf4llm"], keep_core=True)
            try:
                import pymupdf  # type: ignore
            except ImportError:
                import fitz as pymupdf  # type: ignore

            pymupdf4llm_mod = None
            if importlib.util.find_spec("pymupdf4llm") is not None:
                import pymupdf4llm as pymupdf4llm_mod  # type: ignore

            doc = pymupdf.open(work_file)
            try:
                page_count = len(doc)
                md_kw: Dict[str, Any] = {}
                if extract_images:
                    md_kw["write_images"] = True
                    md_kw["image_path"] = str(tmp_img_dir)

                with _Heartbeat("parsing PDF with PyMuPDF4LLM"):
                    if pymupdf4llm_mod is not None and hasattr(pymupdf4llm_mod, "to_markdown"):
                        markdown = str(pymupdf4llm_mod.to_markdown(work_file, **_filter_kwargs(pymupdf4llm_mod.to_markdown, md_kw)))
                    elif hasattr(doc, "to_markdown"):
                        markdown = str(doc.to_markdown(**_filter_kwargs(doc.to_markdown, md_kw)))
                    else:
                        markdown = "\n\n---\n\n".join(doc[i].get_text("text") for i in range(len(doc)))

                if extract_tables:
                    found_tables: List[str] = []
                    for page in doc:
                        try:
                            tf = page.find_tables()
                            for tbl in getattr(tf, "tables", None) or []:
                                if hasattr(tbl, "to_markdown"):
                                    found_tables.append(str(tbl.to_markdown())[:2000])
                        except Exception:
                            continue
                    if found_tables:
                        table_count = len(found_tables)
                        tables_preview = found_tables[:MAX_TABLES_PREVIEW]
                    else:
                        table_count, tables_preview = _extract_markdown_tables(markdown)
            finally:
                doc.close()

        else:
            raise ValueError(f"Unsupported parse backend: {backend}")

        if page_count is None and Path(work_file).suffix.lower() == ".pdf":
            try:
                import pypdfium2 as pdfium  # type: ignore

                pdoc = pdfium.PdfDocument(work_file)
                page_count = len(pdoc)
                pdoc.close()
            except Exception:
                pass
        if page_count is None:
            page_count = 1

        if extract_images:
            zip_target = Path(output_path).with_name(f"{Path(output_path).stem}_images.zip")
            extracted_images_archive = _zip_directory(tmp_img_dir, zip_target)

        if json_payload is None:
            json_payload = {
                "model": model_key,
                "page_count": page_count,
                "table_count": table_count,
                "tables": tables_preview,
                "markdown": markdown,
            }

        out_file = _write_doc_output(
            output_path,
            output_format,
            markdown=markdown,
            plain_text=plain_text,
            html_text=html_text,
            json_payload=json_payload,
        )
        inline_text, truncated, full_chars = _truncate_inline(markdown)
        return {
            "ok": True,
            "model": model_key,
            "markdown": inline_text,
            "text": inline_text,
            "truncated": truncated,
            "full_char_count": full_chars,
            "page_count": page_count,
            "table_count": table_count,
            "tables": tables_preview,
            "output_path": out_file,
            "extracted_images_archive": extracted_images_archive,
            "cache_hit": cache_hit,
            "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt,
            "metadata": meta,
        }
    finally:
        shutil.rmtree(tmp_img_dir, ignore_errors=True)
        if tmp_slice_pdf and os.path.isfile(tmp_slice_pdf):
            try:
                os.unlink(tmp_slice_pdf)
            except OSError:
                pass


# =============================================================================
# Shared VLM Loader & Runner (used by both `ocr` and `extract`)
# =============================================================================
def _load_vlm_model(
    *,
    model_key: str,
    spec: Dict[str, Any],
    repo_id: str,
    params: Dict[str, Any],
    rt: Dict[str, Any],
    reload_model: bool,
) -> Tuple[Any, Any, bool, Dict[str, Any]]:
    vram = float(rt.get("gpu_vram_gb") or 16.0)
    quant = str(params.get("quantization") or "auto").strip().lower()
    if quant == "auto":
        quant = "bnb-4bit" if (spec.get("heavy") and rt.get("cuda_available") and vram <= 26.0) else "none"
    need_bnb = quant in {"bnb-4bit", "bnb-8bit"}

    _ensure_base_deps(need_bnb=need_bnb)
    _ensure_disk_headroom(min_free_gb=40.0, keep_substr=repo_id.replace("/", "--"))

    import torch  # type: ignore

    torch_dtype, dtype_label = _resolve_dtype(str(params.get("dtype") or "auto"), rt)
    cache = _get_cache()
    cache_key = f"vlm|{model_key}|{repo_id}|{quant}|{dtype_label}"
    cache_hit = (not reload_model) and (cache_key in cache)
    if cache_hit:
        model, processor = cache[cache_key]
        return model, processor, True, {"dtype": dtype_label, "quantization": quant}

    clear_model_cache()
    tok = os.environ.get("HF_TOKEN") or None
    load_kw: Dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "device_map": "auto" if rt.get("cuda_available") else "cpu",
    }
    if tok:
        load_kw["token"] = tok
    if need_bnb:
        from transformers import BitsAndBytesConfig  # type: ignore

        load_kw["quantization_config"] = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch_dtype)
            if quant == "bnb-4bit"
            else BitsAndBytesConfig(load_in_8bit=True)
        )

    proc_kw: Dict[str, Any] = {}
    if tok:
        proc_kw["token"] = tok

    with _Heartbeat(f"loading {model_key} ({repo_id})"):
        if spec["backend"] == "qwen_vl":
            from transformers import AutoProcessor  # type: ignore

            try:
                from transformers import Qwen2_5_VLForConditionalGeneration as VLMCls  # type: ignore
            except ImportError:
                from transformers import AutoModelForImageTextToText as VLMCls  # type: ignore

            proc_kw.setdefault("min_pixels", 256 * 28 * 28)
            proc_kw.setdefault("max_pixels", 1280 * 28 * 28)
            model = VLMCls.from_pretrained(repo_id, **load_kw)
            processor = AutoProcessor.from_pretrained(repo_id, **proc_kw)
        else:
            from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

            try:
                model = AutoModelForImageTextToText.from_pretrained(repo_id, **load_kw)
                processor = AutoProcessor.from_pretrained(repo_id, **proc_kw)
            except Exception:
                load_kw["trust_remote_code"] = True
                proc_kw["trust_remote_code"] = True
                model = AutoModelForImageTextToText.from_pretrained(repo_id, **load_kw)
                processor = AutoProcessor.from_pretrained(repo_id, **proc_kw)

    cache[cache_key] = (model, processor)
    return model, processor, False, {"dtype": dtype_label, "quantization": quant}


def _vlm_infer_single_image(model: Any, processor: Any, pil_img: Any, prompt_text: str, max_new_tokens: int) -> str:
    import torch  # type: ignore

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    if hasattr(processor, "apply_chat_template"):
        try:
            chat_str = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[chat_str], images=[pil_img], padding=True, return_tensors="pt")
        except Exception:
            inputs = processor(images=pil_img, text=prompt_text, return_tensors="pt")
    else:
        inputs = processor(images=pil_img, text=prompt_text, return_tensors="pt")

    device = getattr(model, "device", "cuda" if torch.cuda.is_available() else "cpu")
    inputs = inputs.to(device)
    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    if "input_ids" in inputs:
        in_len = inputs["input_ids"].shape[1]
        trimmed = generated_ids[:, in_len:] if generated_ids.shape[1] > in_len else generated_ids
    else:
        trimmed = generated_ids
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()


# =============================================================================
# Task 2: Vision-Language & High-Precision OCR Backends
# =============================================================================
def _default_ocr_prompt(format_mode: str) -> str:
    fm = (format_mode or "markdown").strip().lower()
    if fm == "plain":
        return "Transcribe all text visible in this image accurately in reading order as plain text. Do not add commentary."
    if fm == "latex":
        return "Transcribe all text, tables, and mathematical equations from this image into clean LaTeX. Output only the transcription."
    if fm == "json":
        return "Read all text and tables in this image and return a clean JSON object with keys 'text' and 'tables'. Output valid JSON only."
    return (
        "Perform high-precision OCR on this document image. Preserve headings, paragraphs, reading order, "
        "Markdown tables, and LaTeX math formulas accurately in clean Markdown. Output only the transcribed content."
    )


def _run_ocr(job: Dict[str, Any], rt: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    model_key = str(job.get("model") or "qwen2.5-vl-3b")
    spec = MODEL_SPECS[model_key]
    params = dict(job.get("params") or {})
    file_path = str(job["file_path"])
    output_path = str(job["output_path"])
    output_format = str(params.get("output_format") or "markdown").lower()
    format_mode = str(params.get("format_mode") or "markdown").lower()
    pages_spec = params.get("pages")
    dpi = int(params.get("dpi") or 200)
    max_new_tokens = max(128, min(4096, int(params.get("max_new_tokens") or 2048)))
    reload_model = bool(job.get("reload_model", False))

    if spec["backend"] == "demo":
        fname = os.path.basename(file_path)
        demo_txt = f"[DEMO OCR] Simulated OCR transcription for {fname} (format_mode={format_mode}, dpi={dpi})."
        blocks = [{"page": 1, "text": demo_txt, "confidence": 0.99, "bbox": [[10, 10], [320, 10], [320, 48], [10, 48]]}]
        out_file = _write_doc_output(
            output_path,
            output_format,
            markdown=demo_txt,
            plain_text=demo_txt,
            json_payload={"model": "demo", "page_count": 1, "text": demo_txt, "blocks": blocks},
        )
        return {
            "ok": True,
            "model": "demo",
            "text": demo_txt,
            "markdown": demo_txt,
            "truncated": False,
            "full_char_count": len(demo_txt),
            "page_count": 1,
            "blocks": blocks,
            "output_path": out_file,
            "cache_hit": True,
            "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt,
            "metadata": {"backend": "demo", "format_mode": format_mode, "dpi": dpi},
        }

    backend = spec["backend"]
    repo_id = str(params.get("model_id") or spec["repo_id"]).strip()
    if backend == "custom_vlm" and not repo_id:
        raise ValueError("`model_id` is required when using `custom-vlm-ocr`.")

    _ensure_base_deps()
    max_edge = MAX_VLM_IMAGE_EDGE if backend in {"qwen_vl", "custom_vlm"} else None
    with _Heartbeat("rendering input pages"):
        page_images, total_pages = _render_input_to_images(file_path, pages_spec=pages_spec, dpi=dpi, max_edge=max_edge)

    page_texts: List[Dict[str, Any]] = []
    blocks: List[Dict[str, Any]] = []
    cache_hit = False
    meta: Dict[str, Any] = {
        "backend": backend,
        "repo_id": repo_id,
        "format_mode": format_mode,
        "dpi": dpi,
        "total_input_pages": total_pages,
        "processed_pages": len(page_images),
    }

    if backend in {"qwen_vl", "custom_vlm"}:
        model, processor, cache_hit, vlm_meta = _load_vlm_model(
            model_key=model_key,
            spec=spec,
            repo_id=repo_id,
            params=params,
            rt=rt,
            reload_model=reload_model,
        )
        meta.update(vlm_meta)
        prompt_text = str(params.get("prompt") or _default_ocr_prompt(format_mode))
        with _Heartbeat(f"running {model_key} OCR on {len(page_images)} page(s)"):
            for pnum, img in page_images:
                txt = _vlm_infer_single_image(model, processor, img, prompt_text, max_new_tokens=max_new_tokens)
                page_texts.append({"page": pnum, "text": txt})

    elif backend == "got_ocr":
        _ensure_disk_headroom(min_free_gb=30.0, keep_substr=repo_id.replace("/", "--"))
        import torch  # type: ignore
        from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

        torch_dtype, dtype_label = _resolve_dtype(str(params.get("dtype") or "auto"), rt)
        device = "cuda:0" if rt.get("cuda_available") else "cpu"
        cache = _get_cache()
        cache_key = f"ocr|got_ocr|{repo_id}|{dtype_label}"
        cache_hit = (not reload_model) and (cache_key in cache)
        if cache_hit:
            got_model, got_proc = cache[cache_key]
        else:
            clear_model_cache()
            with _Heartbeat(f"loading {model_key}"):
                got_model = AutoModelForImageTextToText.from_pretrained(
                    repo_id,
                    torch_dtype=torch_dtype,
                    device_map=device,
                )
                got_proc = AutoProcessor.from_pretrained(repo_id)
                cache[cache_key] = (got_model, got_proc)

        use_format = format_mode in {"markdown", "latex", "formatted", "json"}
        meta.update({"dtype": dtype_label, "got_format": use_format})
        with _Heartbeat(f"running GOT-OCR-2.0 on {len(page_images)} page(s)"), torch.inference_mode():
            for pnum, img in page_images:
                proc_kw: Dict[str, Any] = {"return_tensors": "pt"}
                if use_format:
                    proc_kw["format"] = True
                inputs = got_proc(img, **proc_kw).to(device)
                for k, v in list(inputs.items()):
                    if hasattr(v, "is_floating_point") and v.is_floating_point():
                        inputs[k] = v.to(dtype=torch_dtype)
                gen_ids = got_model.generate(
                    **inputs,
                    do_sample=False,
                    tokenizer=got_proc.tokenizer,
                    stop_strings="<|im_end|>",
                    max_new_tokens=max_new_tokens,
                )
                in_len = inputs["input_ids"].shape[1]
                txt = got_proc.decode(gen_ids[0, in_len:], skip_special_tokens=True).strip()
                page_texts.append({"page": pnum, "text": txt})

    elif backend == "trocr":
        _ensure_disk_headroom(min_free_gb=25.0, keep_substr=repo_id.replace("/", "--"))
        import torch  # type: ignore
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel  # type: ignore

        # TrOCR positional embeddings cast hidden_states to float32, so avoid bf16 matmul mismatch
        req_dtype = str(params.get("dtype") or "auto").strip().lower()
        torch_dtype, dtype_label = _resolve_dtype("float32" if req_dtype == "auto" else req_dtype, rt)
        device = "cuda:0" if rt.get("cuda_available") else "cpu"
        cache = _get_cache()
        cache_key = f"ocr|trocr|{repo_id}|{dtype_label}"
        cache_hit = (not reload_model) and (cache_key in cache)
        if cache_hit:
            tr_model, tr_proc = cache[cache_key]
        else:
            clear_model_cache()
            with _Heartbeat(f"loading {model_key}"):
                tr_proc = TrOCRProcessor.from_pretrained(repo_id)
                tr_model = VisionEncoderDecoderModel.from_pretrained(repo_id, torch_dtype=torch_dtype).to(device)
                cache[cache_key] = (tr_model, tr_proc)

        meta["dtype"] = dtype_label
        with _Heartbeat(f"running {model_key} on {len(page_images)} page(s)"), torch.inference_mode():
            for pnum, img in page_images:
                pv = tr_proc(images=img, return_tensors="pt").pixel_values.to(device=device, dtype=torch_dtype)
                gen_ids = tr_model.generate(pv, max_new_tokens=min(max_new_tokens, 512))
                txt = tr_proc.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
                page_texts.append({"page": pnum, "text": txt})

    elif backend == "easyocr":
        if importlib.util.find_spec("easyocr") is None:
            _pip_install(["easyocr>=1.7.1"], keep_core=True)
        import easyocr  # type: ignore
        import numpy as np  # type: ignore

        langs = _normalize_easyocr_langs(params.get("languages"))
        cache = _get_cache()
        cache_key = f"ocr|easyocr|{','.join(langs)}"
        cache_hit = (not reload_model) and (cache_key in cache)
        if cache_hit:
            reader = cache[cache_key]
        else:
            clear_model_cache()
            with _Heartbeat(f"loading EasyOCR ({','.join(langs)})"):
                reader = easyocr.Reader(langs, gpu=bool(rt.get("cuda_available")))
                cache[cache_key] = reader

        meta["languages"] = langs
        with _Heartbeat(f"running EasyOCR on {len(page_images)} page(s)"):
            for pnum, img in page_images:
                detections = reader.readtext(np.asarray(img), detail=1)
                lines: List[str] = []
                for bbox, txt, conf in detections:
                    clean_bbox = [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in bbox]
                    blocks.append(
                        {
                            "page": pnum,
                            "text": str(txt),
                            "confidence": round(float(conf), 4),
                            "bbox": clean_bbox,
                        }
                    )
                    lines.append(str(txt))
                page_texts.append({"page": pnum, "text": "\n".join(lines)})

    else:
        raise ValueError(f"Unsupported OCR backend: {backend}")

    if len(page_texts) == 1:
        combined = page_texts[0]["text"]
    else:
        combined = "\n\n".join(f"<!-- Page {p['page']} -->\n{p['text']}" for p in page_texts)

    json_payload = {
        "model": model_key,
        "page_count": len(page_images),
        "text": combined,
        "pages": page_texts,
        "blocks": blocks,
    }
    out_file = _write_doc_output(
        output_path,
        output_format,
        markdown=combined,
        plain_text=combined,
        json_payload=json_payload,
    )
    inline_text, truncated, full_chars = _truncate_inline(combined)
    return {
        "ok": True,
        "model": model_key,
        "text": inline_text,
        "markdown": inline_text,
        "truncated": truncated,
        "full_char_count": full_chars,
        "page_count": len(page_images),
        "blocks": blocks[:200],
        "output_path": out_file,
        "cache_hit": cache_hit,
        "elapsed_seconds": round(time.time() - t0, 3),
        "runtime": rt,
        "metadata": meta,
    }


# =============================================================================
# Task 3: Structured JSON Extraction
# =============================================================================
def _build_extract_prompt(instruction: Optional[str], schema: Optional[Dict[str, Any]]) -> str:
    parts = [
        "Extract structured data from this document image and return ONLY a single valid JSON object (or JSON array) with no markdown commentary outside the JSON.",
        "Use null for any field not present in the document.",
    ]
    if instruction and str(instruction).strip():
        parts.append(f"Extraction instruction:\n{str(instruction).strip()}")
    if schema:
        parts.append(f"Target JSON schema / field structure:\n{json.dumps(schema, ensure_ascii=False, indent=2)}")
    elif not (instruction and str(instruction).strip()):
        parts.append(
            "Identify the document type and extract all key-value fields, dates, totals, entities, and line-item tables into a well-structured JSON object."
        )
    return "\n\n".join(parts)


def _run_extract(job: Dict[str, Any], rt: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    model_key = str(job.get("model") or "qwen2.5-vl-3b")
    spec = MODEL_SPECS[model_key]
    params = dict(job.get("params") or {})
    file_path = str(job["file_path"])
    instruction = job.get("instruction")
    schema = job.get("schema")
    output_path = str(job["output_path"])
    pages_spec = params.get("pages")
    dpi = int(params.get("dpi") or 200)
    max_new_tokens = max(128, min(4096, int(params.get("max_new_tokens") or 2048)))
    reload_model = bool(job.get("reload_model", False))

    if spec["backend"] == "demo":
        if schema and isinstance(schema, dict):
            extracted = _demo_value_for_schema(schema)
        else:
            extracted = {
                "document_type": "demo_invoice",
                "source_file": os.path.basename(file_path),
                "instruction": instruction or "default extraction",
                "total_amount": 199.95,
                "currency": "USD",
                "items": [{"description": "Demo Line Item", "quantity": 1, "unit_price": 199.95}],
            }
        raw_text = json.dumps(extracted, ensure_ascii=False, indent=2)
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(raw_text + "\n", encoding="utf-8")
        return {
            "ok": True,
            "model": "demo",
            "extracted": extracted,
            "raw_text": raw_text,
            "json_valid": True,
            "page_count": 1,
            "output_path": str(p),
            "cache_hit": True,
            "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt,
            "metadata": {"backend": "demo"},
        }

    backend = spec["backend"]
    if backend not in {"qwen_vl", "custom_vlm"}:
        raise ValueError(f"Model '{model_key}' does not support structured JSON extraction.")
    repo_id = str(params.get("model_id") or spec["repo_id"]).strip()
    if backend == "custom_vlm" and not repo_id:
        raise ValueError("`model_id` is required when using `custom-vlm-ocr`.")

    model, processor, cache_hit, vlm_meta = _load_vlm_model(
        model_key=model_key,
        spec=spec,
        repo_id=repo_id,
        params=params,
        rt=rt,
        reload_model=reload_model,
    )

    with _Heartbeat("rendering input pages"):
        page_images, total_pages = _render_input_to_images(
            file_path, pages_spec=pages_spec, dpi=dpi, max_edge=MAX_VLM_IMAGE_EDGE
        )

    prompt_text = _build_extract_prompt(instruction, schema)
    page_results: List[Dict[str, Any]] = []
    raw_chunks: List[str] = []
    all_valid = True

    with _Heartbeat(f"extracting structured JSON with {model_key} ({len(page_images)} page(s))"):
        for pnum, img in page_images:
            raw = _vlm_infer_single_image(model, processor, img, prompt_text, max_new_tokens=max_new_tokens)
            parsed_obj, ok_json, parse_err = _parse_json_from_vlm(raw)
            if not ok_json:
                all_valid = False
            page_results.append({"page": pnum, "data": parsed_obj, "json_valid": ok_json, "parse_error": parse_err})
            raw_chunks.append(raw)

    if len(page_results) == 1:
        extracted = page_results[0]["data"]
        raw_text = raw_chunks[0]
    else:
        extracted = {"pages": [{"page": r["page"], "data": r["data"]} for r in page_results]}
        raw_text = "\n\n".join(f"--- Page {r['page']} ---\n{raw_chunks[idx]}" for idx, r in enumerate(page_results))

    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(extracted, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    raw_preview, _trunc, _full = _truncate_inline(raw_text, limit=8000)
    return {
        "ok": True,
        "model": model_key,
        "extracted": extracted,
        "raw_text": raw_preview,
        "json_valid": all_valid,
        "page_count": len(page_images),
        "output_path": str(p),
        "cache_hit": cache_hit,
        "elapsed_seconds": round(time.time() - t0, 3),
        "runtime": rt,
        "metadata": {
            "backend": backend,
            "repo_id": repo_id,
            "dpi": dpi,
            "total_input_pages": total_pages,
            **vlm_meta,
        },
    }


def _materialize_remote_url(value: Optional[str], label: str, jid: str, default_ext: str = ".pdf") -> Optional[str]:
    if not value or not str(value).strip():
        return None
    raw = str(value).strip()
    if not raw.lower().startswith(("http://", "https://")):
        return raw
    root = os.environ.get("COLAB_DOC_REMOTE_ROOT") or "/content/colab_doc_ocr_studio_worker"
    in_dir = Path(root) / "inputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    ct_map = {
        "application/pdf": ".pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
        "text/html": ".html",
        "text/plain": ".txt",
        "text/markdown": ".md",
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/webp": ".webp",
        "image/tiff": ".tiff",
        "image/bmp": ".bmp",
    }
    valid_exts = {".pdf", ".docx", ".pptx", ".xlsx", ".html", ".htm", ".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp", ".txt", ".md"}
    last_exc: Optional[Exception] = None
    data = b""
    ctype = ""
    for attempt in range(4):
        req = urllib.request.Request(raw, headers={"User-Agent": "colab-doc-ocr-studio/1.0.3"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
                ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))
    if last_exc is not None:
        raise RuntimeError(f"Colab worker failed to download {label} URL: {last_exc}") from last_exc
    if not data:
        raise RuntimeError(f"Colab worker downloaded empty {label} URL.")
    ext = Path(urllib.parse.urlparse(raw).path).suffix.lower()
    if ext not in valid_exts:
        ext = ct_map.get(ctype, default_ext)
    dest = in_dir / f"{label}_{jid}{ext}"
    dest.write_bytes(data)
    print(f"[colab-doc-ocr-studio] Downloaded {label} directly on Colab ({len(data)} bytes) -> {dest}", flush=True)
    return str(dest)


def _materialize_job_urls(job: Dict[str, Any]) -> Dict[str, Any]:
    jid = str(job.get("job_id") or "job")
    out = dict(job)
    if out.get("file_path"):
        out["file_path"] = _materialize_remote_url(str(out["file_path"]), "file", jid, default_ext=".pdf")
    return out


def _run_job(job: Dict[str, Any]) -> Dict[str, Any]:
    action = str(job.get("action") or "probe").strip().lower()
    rt = probe_runtime()
    if action == "probe":
        return {"ok": True, "action": "probe", "runtime": rt}
    if action == "warmup":
        _ensure_base_deps()
        return {"ok": True, "action": "warmup", "model": job.get("model"), "runtime": probe_runtime()}
    job = _materialize_job_urls(job)
    if action == "parse":
        return _run_parse(job, rt)
    if action == "ocr":
        return _run_ocr(job, rt)
    if action == "extract":
        return _run_extract(job, rt)
    raise ValueError(f"Unsupported remote doc/OCR action: {action}")


def main_from_env() -> None:
    job_path = os.environ.get("COLAB_DOC_JOB_PATH")
    if not job_path or not os.path.isfile(job_path):
        raise RuntimeError(f"COLAB_DOC_JOB_PATH not found: {job_path}")
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    result_path = job.get("result_path")
    try:
        res = _run_job(job)
    except Exception as exc:
        res = {
            "ok": False,
            "error": f"{exc.__class__.__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    if result_path:
        try:
            Path(result_path).parent.mkdir(parents=True, exist_ok=True)
            Path(result_path).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    print(f"{RESULT_SENTINEL}{json.dumps(res, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main_from_env()
