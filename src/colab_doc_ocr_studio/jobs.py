"""Detached background job manager so long Colab doc/OCR operations never hit MCP timeouts."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from .client import ColabDocClient, ColabDocError
from .config import DocOcrStudioConfig


def _jobs_dir(state_dir: Path) -> Path:
    d = state_dir / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _tail_file(path: Path, max_chars: int = 2400) -> str:
    if not path.is_file():
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        if len(text) <= max_chars:
            return text.strip()
        return "...\n" + text[-max_chars:].strip()
    except Exception:
        return ""


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.OpenProcess(0x1000, False, int(pid))
            if not handle:
                return False
            code = ctypes.c_ulong()
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            kernel32.CloseHandle(handle)
            return bool(ok and code.value == 259)
        except Exception:
            return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _serialize_config(cfg: DocOcrStudioConfig) -> Dict[str, Any]:
    return {
        "colab_bin": cfg.colab_bin,
        "session_name": cfg.session_name,
        "gpu": cfg.gpu,
        "tpu": cfg.tpu,
        "high_mem": cfg.high_mem,
        "gpu_fallback_ladder": [[g, hm] for g, hm in cfg.gpu_fallback_ladder],
        "auth_mode": cfg.auth_mode,
        "colab_state_config": cfg.colab_state_config,
        "hf_token_file": str(cfg.hf_token_file) if cfg.hf_token_file else None,
        "output_dir": str(cfg.output_dir),
        "state_dir": str(cfg.state_dir),
        "worker_script": str(cfg.worker_script),
        "remote_root": cfg.remote_root,
        "default_parse_model": cfg.default_parse_model,
        "default_ocr_model": cfg.default_ocr_model,
        "default_extract_model": cfg.default_extract_model,
        "exec_idle_timeout": cfg.exec_idle_timeout,
        "job_wall_timeout": cfg.job_wall_timeout,
        "control_timeout": cfg.control_timeout,
        "auto_start": cfg.auto_start,
        "default_params": dict(cfg.default_params),
    }


def _deserialize_config(raw: Dict[str, Any]) -> DocOcrStudioConfig:
    ladder = tuple((str(g), bool(hm)) for g, hm in raw.get("gpu_fallback_ladder", []))
    cfg = DocOcrStudioConfig(
        colab_bin=raw.get("colab_bin"),
        session_name=str(raw.get("session_name", "colab-doc-ocr-studio")),
        gpu=raw.get("gpu", "AUTO"),
        tpu=raw.get("tpu"),
        high_mem=bool(raw.get("high_mem", True)),
        gpu_fallback_ladder=ladder or DocOcrStudioConfig().gpu_fallback_ladder,
        auth_mode=str(raw.get("auth_mode", "oauth2")),
        colab_state_config=raw.get("colab_state_config"),
        hf_token_file=Path(raw["hf_token_file"]) if raw.get("hf_token_file") else None,
        output_dir=Path(raw["output_dir"]),
        state_dir=Path(raw["state_dir"]),
        worker_script=Path(raw["worker_script"]),
        remote_root=str(raw.get("remote_root", "/content/colab_doc_ocr_studio_worker")),
        default_parse_model=str(raw.get("default_parse_model", "docling")),
        default_ocr_model=str(raw.get("default_ocr_model", "qwen2.5-vl-3b")),
        default_extract_model=str(raw.get("default_extract_model", "qwen2.5-vl-3b")),
        exec_idle_timeout=float(raw.get("exec_idle_timeout", 480.0)),
        job_wall_timeout=float(raw.get("job_wall_timeout", 1800.0)),
        control_timeout=float(raw.get("control_timeout", 180.0)),
        auto_start=bool(raw.get("auto_start", True)),
        default_params=dict(raw.get("default_params") or {}),
    )
    return cfg.validate()


def _format_job_response(rec: Dict[str, Any], log_path: Path) -> Dict[str, Any]:
    status = rec.get("status", "unknown")
    started = float(rec.get("created_at") or time.time())
    ended = rec.get("finished_at")
    elapsed = round((float(ended) if ended else time.time()) - started, 2)
    log_tail = _tail_file(log_path)

    if status == "completed" and isinstance(rec.get("result"), dict):
        out = dict(rec["result"])
        out["job_id"] = rec["job_id"]
        out["status"] = "completed"
        out["elapsed_seconds"] = out.get("elapsed_seconds", elapsed)
        out["result"] = rec["result"]
        return out

    if status == "failed":
        out = {
            "ok": False,
            "status": "failed",
            "job_id": rec["job_id"],
            "action": rec.get("action"),
            "error": rec.get("error") or "Background job failed.",
            "elapsed_seconds": elapsed,
            "log_tail": log_tail,
        }
        if rec.get("returncode") is not None:
            out["returncode"] = rec["returncode"]
        if rec.get("remote_traceback"):
            out["remote_traceback"] = rec["remote_traceback"]
        return out

    if status == "cancelled":
        return {
            "ok": True,
            "status": "cancelled",
            "job_id": rec["job_id"],
            "action": rec.get("action"),
            "elapsed_seconds": elapsed,
            "log_tail": log_tail,
        }

    return {
        "ok": True,
        "status": status,
        "job_id": rec["job_id"],
        "action": rec.get("action"),
        "pid": rec.get("pid"),
        "elapsed_seconds": elapsed,
        "log_tail": log_tail,
        "next_step_hint": (
            f"Job '{rec['job_id']}' is still running in the background. "
            f"Call doc_job_status(job_id='{rec['job_id']}', wait_seconds=60) to continue waiting."
        ),
    }


def start_background_job(
    config: DocOcrStudioConfig,
    *,
    action: str,
    kwargs: Dict[str, Any],
    wait_seconds: float = 20.0,
) -> Dict[str, Any]:
    jdir = _jobs_dir(config.state_dir)
    jid = f"{action}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    job_file = jdir / f"{jid}.json"
    log_file = jdir / f"{jid}.log"

    record: Dict[str, Any] = {
        "job_id": jid,
        "action": action,
        "status": "queued",
        "pid": None,
        "created_at": time.time(),
        "started_at": None,
        "finished_at": None,
        "config": _serialize_config(config),
        "kwargs": kwargs,
        "result": None,
        "error": None,
    }
    _atomic_write_json(job_file, record)

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["COLAB_DOC_STREAM_LOGS"] = "1"
    pkg_parent = str(Path(__file__).resolve().parents[1])
    prev_py = env.get("PYTHONPATH", "")
    if pkg_parent not in prev_py.split(os.pathsep):
        env["PYTHONPATH"] = f"{pkg_parent}{os.pathsep}{prev_py}" if prev_py else pkg_parent

    cmd = [sys.executable, "-m", "colab_doc_ocr_studio.jobs", "--run", str(job_file)]
    pop_kw: Dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "env": env,
        "close_fds": True,
    }
    if os.name == "nt":
        pop_kw["creationflags"] = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
        )
    else:
        pop_kw["start_new_session"] = True

    with log_file.open("ab") as log_fh:
        pop_kw["stdout"] = log_fh
        pop_kw["stderr"] = subprocess.STDOUT
        proc = subprocess.Popen(cmd, **pop_kw)

    record["pid"] = proc.pid
    _atomic_write_json(job_file, record)

    return get_job_status(config, job_id=jid, wait_seconds=wait_seconds)


def get_job_status(
    config: DocOcrStudioConfig,
    *,
    job_id: Optional[str] = None,
    wait_seconds: float = 0.0,
) -> Dict[str, Any]:
    jdir = _jobs_dir(config.state_dir)
    if not job_id:
        rows: List[Dict[str, Any]] = []
        files = sorted(jdir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:15]
        for f in files:
            rec = _read_json(f)
            if not rec:
                continue
            status = rec.get("status", "unknown")
            if status in {"queued", "running"} and rec.get("pid") and not _pid_alive(rec.get("pid")):
                status = "failed"
            rows.append(
                {
                    "job_id": rec.get("job_id"),
                    "action": rec.get("action"),
                    "status": status,
                    "created_at": rec.get("created_at"),
                    "finished_at": rec.get("finished_at"),
                }
            )
        return {"ok": True, "jobs": rows}

    safe_id = os.path.basename(job_id.strip())
    job_file = jdir / f"{safe_id}.json"
    log_file = jdir / f"{safe_id}.log"
    if not job_file.is_file():
        return {"ok": False, "error": f"Job not found: {safe_id}"}

    deadline = time.time() + max(0.0, float(wait_seconds))
    while True:
        rec = _read_json(job_file) or {"job_id": safe_id, "status": "unknown"}
        status = rec.get("status", "unknown")
        if status in {"completed", "failed", "cancelled"}:
            return _format_job_response(rec, log_file)

        pid = rec.get("pid")
        age = time.time() - float(rec.get("created_at") or time.time())
        if pid and age > 2.0 and not _pid_alive(pid):
            rec2 = _read_json(job_file) or rec
            if rec2.get("status") in {"completed", "failed", "cancelled"}:
                return _format_job_response(rec2, log_file)
            rec2["status"] = "failed"
            rec2["finished_at"] = time.time()
            rec2["error"] = "Background job process exited unexpectedly before writing final result."
            _atomic_write_json(job_file, rec2)
            return _format_job_response(rec2, log_file)

        remaining = deadline - time.time()
        if remaining <= 0:
            return _format_job_response(rec, log_file)
        time.sleep(min(0.4, remaining))


def cancel_job(config: DocOcrStudioConfig, *, job_id: str) -> Dict[str, Any]:
    jdir = _jobs_dir(config.state_dir)
    safe_id = os.path.basename(job_id.strip())
    job_file = jdir / f"{safe_id}.json"
    log_file = jdir / f"{safe_id}.log"
    rec = _read_json(job_file)
    if not rec:
        return {"ok": False, "error": f"Job not found: {safe_id}"}

    pid = rec.get("pid")
    terminated = False
    if pid and _pid_alive(pid):
        try:
            if os.name == "nt":
                os.kill(int(pid), signal.SIGTERM)
            else:
                os.killpg(int(pid), signal.SIGTERM)
            terminated = True
        except Exception:
            try:
                os.kill(int(pid), signal.SIGTERM)
                terminated = True
            except Exception:
                pass

    if rec.get("status") not in {"completed", "failed"}:
        rec["status"] = "cancelled"
        rec["finished_at"] = time.time()
        _atomic_write_json(job_file, rec)

    out = _format_job_response(rec, log_file)
    out["terminated_pid"] = pid if terminated else None
    return out


def _execute_job_file(job_file: Path) -> int:
    rec = _read_json(job_file)
    if not rec:
        print(f"[doc-job] Could not read job file: {job_file}", flush=True)
        return 1

    rec["status"] = "running"
    rec["pid"] = os.getpid()
    rec["started_at"] = time.time()
    _atomic_write_json(job_file, rec)

    try:
        cfg = _deserialize_config(rec["config"])
        client = ColabDocClient(cfg)
        action = str(rec["action"])
        kwargs = dict(rec.get("kwargs") or {})
        print(f"[doc-job] Starting {action} (job_id={rec['job_id']})", flush=True)
        if action == "start_session":
            res = client.start_session(**kwargs)
        elif action == "parse":
            res = client.parse(**kwargs)
        elif action == "ocr":
            res = client.ocr(**kwargs)
        elif action == "extract":
            res = client.extract(**kwargs)
        else:
            raise ValueError(f"Unsupported background action: {action}")

        rec["status"] = "completed"
        rec["finished_at"] = time.time()
        rec["result"] = res
        _atomic_write_json(job_file, rec)
        print(f"[doc-job] Completed {action} (job_id={rec['job_id']})", flush=True)
        return 0
    except ColabDocError as exc:
        rec["status"] = "failed"
        rec["finished_at"] = time.time()
        rec["error"] = str(exc)
        if exc.returncode is not None:
            rec["returncode"] = exc.returncode
        if exc.remote_traceback:
            rec["remote_traceback"] = exc.remote_traceback
        _atomic_write_json(job_file, rec)
        print(f"[doc-job] Failed: {exc}", flush=True)
        return 1
    except Exception as exc:
        rec["status"] = "failed"
        rec["finished_at"] = time.time()
        rec["error"] = f"{exc.__class__.__name__}: {exc}"
        rec["remote_traceback"] = traceback.format_exc()
        _atomic_write_json(job_file, rec)
        print(f"[doc-job] Unhandled error:\n{traceback.format_exc()}", flush=True)
        return 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Colab Doc & OCR Studio detached job runner")
    parser.add_argument("--run", required=True, help="Path to job JSON file")
    args = parser.parse_args(argv)
    return _execute_job_file(Path(args.run))


if __name__ == "__main__":
    sys.exit(main())
