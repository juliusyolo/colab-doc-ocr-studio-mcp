"""CLI entrypoint for Colab Doc & OCR Studio."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from .client import ColabDocClient
from .config import load_config


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="colab-doc-ocr-studio",
        description="Run open-source document parsing, OCR & structured JSON extraction models on Google Colab GPUs",
    )
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_models = sub.add_parser("models")
    p_models.add_argument("--task", default="all", choices=["all", "parse", "ocr", "extract"])
    sub.add_parser("doctor")
    sub.add_parser("sessions")

    p_status = sub.add_parser("status")
    p_status.add_argument("--session", default=None)
    p_status.add_argument("--probe", action="store_true")

    p_parse = sub.add_parser("parse")
    p_parse.add_argument("file_path")
    p_parse.add_argument("--model", default=None)
    p_parse.add_argument("--pages", default=None)
    p_parse.add_argument("--format", default="markdown", choices=["markdown", "json", "html", "txt"])
    p_parse.add_argument("--no-ocr", action="store_true")
    p_parse.add_argument("--no-tables", action="store_true")
    p_parse.add_argument("--extract-images", action="store_true")
    p_parse.add_argument("--languages", default=None, help="Comma-separated language codes, e.g. en,zh")
    p_parse.add_argument("--output-dir", default=None)

    p_ocr = sub.add_parser("ocr")
    p_ocr.add_argument("file_path")
    p_ocr.add_argument("--model", default=None)
    p_ocr.add_argument("--model-id", default=None)
    p_ocr.add_argument("--prompt", default=None)
    p_ocr.add_argument("--format-mode", default="markdown", choices=["markdown", "plain", "latex", "json", "formatted"])
    p_ocr.add_argument("--pages", default=None)
    p_ocr.add_argument("--dpi", type=int, default=200)
    p_ocr.add_argument("--languages", default=None, help="Comma-separated language codes, e.g. en,zh")
    p_ocr.add_argument("--format", default="markdown", choices=["markdown", "json", "txt"])
    p_ocr.add_argument("--output-dir", default=None)

    p_ext = sub.add_parser("extract")
    p_ext.add_argument("file_path")
    p_ext.add_argument("--instruction", default=None)
    p_ext.add_argument("--schema", default=None, help="JSON object string describing fields/schema")
    p_ext.add_argument("--model", default=None)
    p_ext.add_argument("--model-id", default=None)
    p_ext.add_argument("--pages", default=None)
    p_ext.add_argument("--dpi", type=int, default=200)
    p_ext.add_argument("--output-dir", default=None)

    p_rk = sub.add_parser("restart-kernel")
    p_rk.add_argument("--session", default=None)

    p_stop = sub.add_parser("stop")
    p_stop.add_argument("--session", default=None)
    p_stop.add_argument("--all", action="store_true")

    args = parser.parse_args(argv)
    client = ColabDocClient(load_config(args.config))

    if args.cmd == "models":
        res = client.list_models(task=args.task)
    elif args.cmd == "doctor":
        res = client.doctor()
    elif args.cmd == "sessions":
        res = client.list_sessions()
    elif args.cmd == "status":
        res = client.status(session_name=args.session, probe_remote=args.probe)
    elif args.cmd == "parse":
        params: Dict[str, Any] = {
            "ocr_enabled": not args.no_ocr,
            "extract_tables": not args.no_tables,
            "extract_images": args.extract_images,
            "output_format": args.format,
        }
        if args.pages:
            params["pages"] = args.pages
        if args.languages:
            params["languages"] = [x.strip() for x in args.languages.split(",") if x.strip()]
        res = client.parse(
            file_path=args.file_path,
            model=args.model,
            output_dir=args.output_dir,
            params=params,
        )
    elif args.cmd == "ocr":
        params = {
            "format_mode": args.format_mode,
            "dpi": args.dpi,
            "output_format": args.format,
        }
        if args.model_id:
            params["model_id"] = args.model_id
        if args.prompt:
            params["prompt"] = args.prompt
        if args.pages:
            params["pages"] = args.pages
        if args.languages:
            params["languages"] = [x.strip() for x in args.languages.split(",") if x.strip()]
        res = client.ocr(
            file_path=args.file_path,
            model=args.model,
            output_dir=args.output_dir,
            params=params,
        )
    elif args.cmd == "extract":
        schema_obj = json.loads(args.schema) if args.schema else None
        params = {"dpi": args.dpi}
        if args.model_id:
            params["model_id"] = args.model_id
        if args.pages:
            params["pages"] = args.pages
        res = client.extract(
            file_path=args.file_path,
            instruction=args.instruction,
            schema=schema_obj,
            model=args.model,
            output_dir=args.output_dir,
            params=params,
        )
    elif args.cmd == "restart-kernel":
        res = client.restart_kernel(session_name=args.session)
    elif args.cmd == "stop":
        res = client.stop_session(session_name=args.session, stop_all=args.all)
    else:
        raise ValueError(f"Unknown command: {args.cmd}")

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
