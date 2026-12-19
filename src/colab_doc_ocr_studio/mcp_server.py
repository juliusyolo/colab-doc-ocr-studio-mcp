"""Universal Zero-Dependency Stdio MCP Server for Colab Doc & OCR Studio.

Unified single MCP service covering all 3 open-source document & OCR modalities on Google Colab GPUs:
- Full Document Parsing (`doc_parse`): IBM Docling v2, Marker v2, MinerU v4, PyMuPDF4LLM.
- Vision-Language & High-Precision OCR (`doc_ocr`): Qwen2.5-VL 3B/7B, GOT-OCR-2.0, TrOCR Printed/Handwritten, EasyOCR, Custom HF VLM.
- Structured JSON Extraction (`doc_extract`): Qwen2.5-VL 3B/7B or Custom HF VLM with schema/instruction-guided JSON extraction.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from typing import Any, Dict, List, Optional, TextIO, Tuple

from . import __version__
from .client import ColabDocClient, ColabDocError
from .config import DocOcrStudioConfig, load_config
from .jobs import cancel_job, get_job_status, start_background_job
from .models import DOC_MODELS

SERVER_NAME = "colab-doc-ocr-studio-mcp"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

SERVER_INSTRUCTIONS = (
    "Colab Doc & OCR Studio runs mainstream open-source document parsing, OCR, and structured JSON extraction models on Google Colab GPUs in one unified service:\n"
    "- Full Document Parsing (`doc_parse`): `docling` (PDF/DOCX/PPTX/HTML/images), `marker` (Marker v2 PDF/LaTeX/equations), `mineru` (MinerU v4 ZH/EN papers & tables), `pymupdf4llm` (fast digital PDF)\n"
    "- Vision-Language & High-Precision OCR (`doc_ocr`): `qwen2.5-vl-3b`, `qwen2.5-vl-7b` (auto 4-bit on <=26 GB GPUs), `got-ocr-2.0` (plain & formatted Markdown/LaTeX), `trocr-large-printed`, `trocr-large-handwritten`, `easyocr` (bounding boxes + confidences), `custom-vlm-ocr`\n"
    "- Structured JSON Extraction (`doc_extract`): `qwen2.5-vl-3b`, `qwen2.5-vl-7b`, `custom-vlm-ocr` — extracts clean JSON from receipts, invoices, contracts, charts, or PDFs given a `schema` and/or `instruction`.\n\n"
    "Workflow:\n"
    "1. Call `doc_list_models(task='all'|'parse'|'ocr'|'extract')` or `doc_doctor` to inspect models and Colab readiness.\n"
    "2. Call `doc_parse`, `doc_ocr`, or `doc_extract`. Long downloads/inference run detached in the background and return `job_id` within `wait_seconds`.\n"
    "3. If `status == 'running'`, poll `doc_job_status(job_id=..., wait_seconds=60)` until `status == 'completed'`.\n"
    "4. Always call `doc_stop_session` when finished to stop Google Colab Compute Units billing."
)

_MAX_MCP_WAIT_SECONDS = 540.0
_GPU_ENUM = ["AUTO", "H100", "A100", "L4", "G4", "T4", "CPU"]
_ALL_MODELS = list(DOC_MODELS.keys())
_PARSE_MODELS = [k for k, v in DOC_MODELS.items() if "parse" in v.tasks]
_OCR_MODELS = [k for k, v in DOC_MODELS.items() if "ocr" in v.tasks]
_EXTRACT_MODELS = [k for k, v in DOC_MODELS.items() if "extract" in v.tasks]


def _clamp_wait(raw: Any, default: float = 20.0) -> float:
    if raw is None:
        return default
    try:
        return max(0.0, min(_MAX_MCP_WAIT_SECONDS, float(raw)))
    except Exception:
        return default


TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "doc_list_models",
        "description": "List all built-in mainstream open-source document parsing, OCR, and structured JSON extraction models with repo IDs, capabilities, input formats, languages, license, and GPU recommendations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "enum": ["all", "parse", "ocr", "extract"],
                    "description": "Optional filter: all (default), parse, ocr, or extract.",
                }
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "doc_doctor",
        "description": "Check bundled/local Google Colab CLI, OAuth/ADC login status, Compute Units balance, HF_TOKEN readiness, and setup steps.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "doc_sessions",
        "description": "List all active Google Colab sessions on the authenticated account.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "doc_status",
        "description": "Check target Colab session status and Compute Units balance; optionally probe remote GPU hardware and cached doc/OCR models.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "probe_remote": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "doc_start_session",
        "description": "Provision or reuse a persistent Colab GPU VM (with AUTO capacity fallback L4 -> A100 -> T4), sync worker, and optionally pre-install base dependencies.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "high_mem": {"type": "boolean"},
                "model": {"type": "string", "enum": _ALL_MODELS},
                "warmup": {"type": "boolean"},
                "force_recreate": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "doc_parse",
        "description": "Full Document Parsing: convert PDF, DOCX, PPTX, HTML, or scanned images into clean Markdown, JSON, HTML, or TXT with layout recovery, reading order, tables, formulas, and optional figure extraction using Docling v2, Marker v2, MinerU v4, or PyMuPDF4LLM.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "minLength": 1, "description": "Local path to PDF, DOCX, PPTX, HTML, PNG, JPG, or TIFF document."},
                "model": {"type": "string", "enum": _PARSE_MODELS},
                "pages": {"type": "string", "description": "Optional 1-based page range string, e.g. '1-5' or '1,3,5'."},
                "ocr_enabled": {"type": "boolean", "description": "Enable OCR for scanned pages/images (default true)."},
                "extract_tables": {"type": "boolean", "description": "Enable structured table extraction and table previews (default true)."},
                "extract_images": {"type": "boolean", "description": "Extract embedded figures/images and download them as a zip archive (default false)."},
                "languages": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional language hints (e.g. ['en', 'zh']).",
                },
                "output_format": {"type": "string", "enum": ["markdown", "json", "html", "txt"]},
                "output_dir": {"type": "string"},
                "output_name": {"type": "string"},
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "extra_params": {"type": "object"},
                "reload_model": {"type": "boolean"},
                "stop_after": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "required": ["file_path"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "doc_ocr",
        "description": "Vision-Language & High-Precision OCR: read text, tables, math formulas, receipts, invoices, contracts, screenshots, or handwriting from images or PDFs (auto-rendered page-by-page) using Qwen2.5-VL 3B/7B, GOT-OCR-2.0, TrOCR Printed/Handwritten, EasyOCR (bounding boxes + confidences), or custom HF VLM.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "minLength": 1, "description": "Local path to image (PNG/JPG/WEBP/TIFF) or PDF file."},
                "model": {"type": "string", "enum": _OCR_MODELS},
                "model_id": {"type": "string", "description": "Custom Hugging Face Vision-Language repo ID (required for custom-vlm-ocr)."},
                "prompt": {"type": "string", "description": "Custom OCR instruction prompt for Vision-Language models (Qwen2.5-VL / custom-vlm-ocr)."},
                "format_mode": {
                    "type": "string",
                    "enum": ["markdown", "plain", "latex", "json", "formatted"],
                    "description": "OCR output formatting style (default 'markdown'; GOT-OCR-2.0 uses 'plain' vs 'formatted'/'markdown'/'latex').",
                },
                "languages": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Language codes for EasyOCR (e.g. ['en', 'zh'] — 'zh' maps automatically to 'ch_sim').",
                },
                "pages": {"type": "string", "description": "Optional 1-based page range string when input is a PDF or multi-page TIFF (e.g. '1-3' or '1,4')."},
                "dpi": {"type": "integer", "minimum": 100, "maximum": 350, "description": "PDF rendering DPI (100-350, default 200)."},
                "max_new_tokens": {"type": "integer", "minimum": 128, "maximum": 4096},
                "quantization": {"type": "string", "enum": ["auto", "none", "bnb-4bit", "bnb-8bit"]},
                "dtype": {"type": "string", "enum": ["auto", "bfloat16", "float16", "float32"]},
                "output_format": {"type": "string", "enum": ["markdown", "json", "txt"]},
                "output_dir": {"type": "string"},
                "output_name": {"type": "string"},
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "extra_params": {"type": "object"},
                "reload_model": {"type": "boolean"},
                "stop_after": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "required": ["file_path"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "doc_extract",
        "description": "Structured JSON Extraction: extract typed JSON fields/tables from an invoice, receipt, contract, resume, chart, or PDF according to a user-provided JSON `schema` and/or `instruction` using Qwen2.5-VL 3B/7B or a custom HF VLM.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "minLength": 1, "description": "Local path to image or PDF document."},
                "instruction": {"type": "string", "description": "Natural-language extraction instruction describing what fields or tables to extract."},
                "schema": {"type": "object", "description": "Optional JSON schema or field/type blueprint describing desired JSON structure."},
                "model": {"type": "string", "enum": _EXTRACT_MODELS},
                "model_id": {"type": "string", "description": "Custom Hugging Face Vision-Language repo ID (required for custom-vlm-ocr)."},
                "pages": {"type": "string", "description": "Optional 1-based page range string when input is a PDF (e.g. '1-3')."},
                "dpi": {"type": "integer", "minimum": 100, "maximum": 350, "description": "PDF rendering DPI (100-350, default 200)."},
                "max_new_tokens": {"type": "integer", "minimum": 128, "maximum": 4096},
                "quantization": {"type": "string", "enum": ["auto", "none", "bnb-4bit", "bnb-8bit"]},
                "dtype": {"type": "string", "enum": ["auto", "bfloat16", "float16", "float32"]},
                "output_dir": {"type": "string"},
                "output_name": {"type": "string"},
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "extra_params": {"type": "object"},
                "reload_model": {"type": "boolean"},
                "stop_after": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "required": ["file_path"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "doc_job_status",
        "description": "Poll a running background doc/OCR job (start_session / parse / ocr / extract) waiting up to wait_seconds, or list recent jobs if job_id is omitted.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "doc_job_cancel",
        "description": "Cancel a running local background doc/OCR job process by job_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "doc_restart_kernel",
        "description": "Restart the remote Colab Python kernel to clear VRAM and cached doc/OCR models without terminating the VM.",
        "inputSchema": {
            "type": "object",
            "properties": {"session_name": {"type": "string"}},
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "doc_stop_session",
        "description": "Terminate one or all active Google Colab sessions immediately to stop Compute Units billing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "stop_all": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True},
    },
]


def _extract_params(args: Dict[str, Any], keys: Tuple[str, ...]) -> Dict[str, Any]:
    return {k: args[k] for k in keys if k in args and args[k] is not None}


class DocOcrMCPServer:
    def __init__(self, config: DocOcrStudioConfig) -> None:
        self.config = config
        self.client = ColabDocClient(config)

    def _call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        args = arguments or {}
        if name == "doc_list_models":
            return self.client.list_models(task=args.get("task"))
        if name == "doc_doctor":
            return self.client.doctor()
        if name == "doc_sessions":
            return self.client.list_sessions()
        if name == "doc_status":
            return self.client.status(
                session_name=args.get("session_name"),
                probe_remote=bool(args.get("probe_remote", False)),
            )
        if name == "doc_start_session":
            return start_background_job(
                self.config,
                action="start_session",
                kwargs={
                    "session_name": args.get("session_name"),
                    "gpu": args.get("gpu"),
                    "high_mem": args.get("high_mem"),
                    "warmup": bool(args.get("warmup", False)),
                    "model": args.get("model"),
                    "force_recreate": bool(args.get("force_recreate", False)),
                },
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=20.0),
            )
        if name == "doc_parse":
            if not args.get("file_path"):
                raise ValueError("`file_path` is required for `doc_parse`.")
            params = _extract_params(
                args,
                (
                    "pages",
                    "ocr_enabled",
                    "extract_tables",
                    "extract_images",
                    "languages",
                    "output_format",
                    "extra_params",
                ),
            )
            return start_background_job(
                self.config,
                action="parse",
                kwargs={
                    "file_path": str(args["file_path"]),
                    "model": args.get("model"),
                    "output_dir": args.get("output_dir"),
                    "output_name": args.get("output_name"),
                    "session_name": args.get("session_name"),
                    "gpu": args.get("gpu"),
                    "params": params,
                    "reload_model": bool(args.get("reload_model", False)),
                    "stop_after": bool(args.get("stop_after", False)),
                },
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=20.0),
            )
        if name == "doc_ocr":
            if not args.get("file_path"):
                raise ValueError("`file_path` is required for `doc_ocr`.")
            params = _extract_params(
                args,
                (
                    "model_id",
                    "prompt",
                    "format_mode",
                    "languages",
                    "pages",
                    "dpi",
                    "max_new_tokens",
                    "quantization",
                    "dtype",
                    "output_format",
                    "extra_params",
                ),
            )
            return start_background_job(
                self.config,
                action="ocr",
                kwargs={
                    "file_path": str(args["file_path"]),
                    "model": args.get("model"),
                    "output_dir": args.get("output_dir"),
                    "output_name": args.get("output_name"),
                    "session_name": args.get("session_name"),
                    "gpu": args.get("gpu"),
                    "params": params,
                    "reload_model": bool(args.get("reload_model", False)),
                    "stop_after": bool(args.get("stop_after", False)),
                },
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=20.0),
            )
        if name == "doc_extract":
            if not args.get("file_path"):
                raise ValueError("`file_path` is required for `doc_extract`.")
            params = _extract_params(
                args,
                (
                    "model_id",
                    "pages",
                    "dpi",
                    "max_new_tokens",
                    "quantization",
                    "dtype",
                    "extra_params",
                ),
            )
            return start_background_job(
                self.config,
                action="extract",
                kwargs={
                    "file_path": str(args["file_path"]),
                    "instruction": args.get("instruction"),
                    "schema": args.get("schema"),
                    "model": args.get("model"),
                    "output_dir": args.get("output_dir"),
                    "output_name": args.get("output_name"),
                    "session_name": args.get("session_name"),
                    "gpu": args.get("gpu"),
                    "params": params,
                    "reload_model": bool(args.get("reload_model", False)),
                    "stop_after": bool(args.get("stop_after", False)),
                },
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=20.0),
            )
        if name == "doc_job_status":
            return get_job_status(
                self.config,
                job_id=args.get("job_id"),
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=0.0),
            )
        if name == "doc_job_cancel":
            if not args.get("job_id"):
                raise ValueError("`job_id` is required for `doc_job_cancel`.")
            return cancel_job(self.config, job_id=str(args["job_id"]))
        if name == "doc_restart_kernel":
            return self.client.restart_kernel(session_name=args.get("session_name"))
        if name == "doc_stop_session":
            return self.client.stop_session(
                session_name=args.get("session_name"),
                stop_all=bool(args.get("stop_all", False)),
            )
        raise ValueError(f"Unknown tool: {name}")

    def handle_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "notifications/initialized":
            return None
        if method == "initialize":
            params = msg.get("params") or {}
            pv = params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": pv,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": __version__},
                    "instructions": SERVER_INSTRUCTIONS,
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFINITIONS}}
        if method == "tools/call":
            params = msg.get("params") or {}
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            try:
                payload = self._call_tool(tool_name, tool_args)
                is_err = payload.get("ok") is False
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                        "isError": is_err,
                    },
                }
            except (ColabDocError, ValueError, FileNotFoundError) as exc:
                err_obj: Dict[str, Any] = {"ok": False, "error": str(exc)}
                if isinstance(exc, ColabDocError) and exc.remote_traceback:
                    err_obj["remote_traceback"] = exc.remote_traceback
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_obj, ensure_ascii=False, indent=2)}],
                        "isError": True,
                    },
                }
            except Exception as exc:
                err_obj = {
                    "ok": False,
                    "error": f"{exc.__class__.__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_obj, ensure_ascii=False, indent=2)}],
                        "isError": True,
                    },
                }
        if req_id is None:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def serve_stdio(self, inp: TextIO = sys.stdin, out: TextIO = sys.stdout) -> int:
        for line in inp:
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
                out.write(json.dumps(resp) + "\n")
                out.flush()
                continue
            resp = self.handle_message(msg)
            if resp is not None:
                out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out.flush()
        return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Colab Doc & OCR Studio stdio MCP server")
    parser.add_argument("--config", default=None, help="Optional JSON config file path")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    return DocOcrMCPServer(cfg).serve_stdio()


if __name__ == "__main__":
    sys.exit(main())
