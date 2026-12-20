"""Cross-platform Colab Doc & OCR Studio client with AUTO GPU fallback and self-healing."""

from __future__ import annotations

import contextlib
import hashlib
import ipaddress
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from .config import DocOcrStudioConfig, normalize_gpu, normalize_tpu
from .models import DOC_MODELS, list_models_payload, normalize_doc_model

try:
    import fcntl  # type: ignore
except ImportError:
    fcntl = None  # type: ignore

try:
    import msvcrt  # type: ignore
except ImportError:
    msvcrt = None  # type: ignore

RESULT_SENTINEL = "__COLAB_DOC_OCR_STUDIO_RESULT_JSON__:"

_STALE_PATTERNS = (
    "session not found",
    "no active session",
    "assignment not found",
    "kernel not found",
    "runtime not found",
    "runtime disconnected",
    "kernel died",
    "websocketconnectionclosedexception",
    "connection is already closed",
)

_CAPACITY_503_PATTERNS = (
    "http 503",
    "503",
    "temporarily unavailable",
    "no backend",
    "capacity",
    "unable to assign",
)

_TRANSIENT_NET_PATTERNS = (
    "connectionreseterror",
    "connection aborted",
    "connection reset by peer",
    "connection was lost",
    "remotedisconnected",
    "ssleoferror",
    "unexpected eof while reading",
    "proxyerror",
    "tunnel connection failed",
)

_AUTH_ERR_PATTERNS = (
    "401",
    "403",
    "unauthorized",
    "unauthenticated",
    "invalid_grant",
    "refresherror",
    "credentials",
    "not logged in",
    "oauth",
)

_REMOTE_DISPATCH = """\
import importlib, os, sys
_root = os.environ["COLAB_DOC_REMOTE_ROOT"]
if _root not in sys.path:
    sys.path.insert(0, _root)
_wf = os.path.join(_root, "worker.py")
_st = os.stat(_wf)
_sig = (_st.st_mtime_ns, _st.st_size)
if "worker" in sys.modules:
    import worker
    if getattr(worker, "__doc_ocr_studio_sig__", None) != _sig:
        worker = importlib.reload(worker)
else:
    import worker
worker.__doc_ocr_studio_sig__ = _sig
worker.main_from_env()
"""


class ColabDocError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        returncode: Optional[int] = None,
        stdout: str = "",
        stderr: str = "",
        remote_traceback: str = "",
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.remote_traceback = remote_traceback


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_slug(text: str, max_len: int = 28) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")
    return slug[:max_len] or "doc"


def _extract_sentinel(stdout: str) -> Optional[Dict[str, Any]]:
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if s.startswith(RESULT_SENTINEL):
            return json.loads(s[len(RESULT_SENTINEL) :])
    return None


def _maybe_unwrap_jupytext(path: Path) -> None:
    """Unwrap Colab Jupyter Jupytext JSON envelope if Jupyter intercepted a .md/.py download."""
    if not path.is_file() or path.suffix.lower() in {".ipynb", ".json", ".zip"}:
        return
    try:
        raw = path.read_text(encoding="utf-8")
    except Exception:
        return
    stripped = raw.lstrip()
    if not stripped.startswith("{") or '"jupytext"' not in stripped[:600]:
        return
    try:
        nb = json.loads(stripped)
        if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
            return
        if not isinstance((nb.get("metadata") or {}).get("jupytext"), dict):
            return
        parts: List[str] = []
        for cell in nb["cells"]:
            if not isinstance(cell, dict):
                continue
            src = cell.get("source", "")
            if isinstance(src, list):
                parts.append("".join(str(x) for x in src))
            elif isinstance(src, str):
                parts.append(src)
        path.write_text("\n\n".join(parts), encoding="utf-8")
    except Exception:
        return


def _redact_args(args: List[str]) -> str:
    safe: List[str] = []
    for arg in args:
        if "=" in arg:
            k, _ = arg.split("=", 1)
            if any(tok in k.upper() for tok in ("TOKEN", "SECRET", "KEY", "PASSWORD")):
                safe.append(f"{k}=<REDACTED>")
                continue
        safe.append(arg)
    return " ".join(safe)


def _match_any(text: str, patterns: Tuple[str, ...]) -> bool:
    low = text.lower()
    return any(p in low for p in patterns)


_DOC_EXTS = {".pdf", ".docx", ".pptx", ".xlsx", ".html", ".htm", ".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp", ".txt", ".md"}
_CT_TO_EXT = {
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


def _is_remote_public_http_url(value: Optional[str]) -> bool:
    if not value:
        return False
    raw = str(value).strip()
    if not raw.lower().startswith(("http://", "https://")):
        return False
    host = (urllib.parse.urlparse(raw).hostname or "").lower()
    if not host or host in {"localhost"} or host.endswith((".local", ".internal", ".localhost")):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            return False
    except ValueError:
        pass
    return True


def _input_stem(src: Union[Path, str], default: str = "document") -> str:
    if isinstance(src, str):
        return Path(urllib.parse.urlparse(src).path).stem or default
    return src.stem or default


def _resolve_doc_input(value: str, label: str, tmpdir: Path, default_ext: str = ".pdf") -> Union[Path, str]:
    if not value or not str(value).strip():
        raise ValueError(f"`{label}` cannot be empty.")
    raw = str(value).strip()
    if _is_remote_public_http_url(raw):
        return raw
    if raw.lower().startswith(("http://", "https://")):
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
            raise ColabDocError(f"Failed to download {label} URL: {last_exc}") from last_exc
        if not data:
            raise ColabDocError(f"Downloaded {label} URL is empty.")
        url_path = Path(urllib.parse.urlparse(raw).path)
        ext = url_path.suffix.lower()
        if ext not in _DOC_EXTS:
            ext = _CT_TO_EXT.get(ctype, default_ext)
        stem = _sanitize_slug(url_path.stem or "document", 20)
        dest = tmpdir / f"{stem}{ext}"
        dest.write_bytes(data)
        return dest
    p = Path(os.path.expanduser(raw)).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"{label} not found: {p}")
    return p


def _normalize_doc_ext(output_format: Optional[str], *, allowed: Tuple[str, ...], default: str) -> Tuple[str, str]:
    fmt = (output_format or default).strip().lower().lstrip(".")
    if fmt == "md":
        fmt = "markdown"
    if fmt not in allowed:
        fmt = default
    ext_map = {
        "markdown": ".md",
        "json": ".json",
        "html": ".html",
        "txt": ".txt",
    }
    return fmt, ext_map.get(fmt, ".md")


class ColabDocClient:
    """Drives persistent Google Colab GPU VMs for open-source document parsing, OCR, and JSON extraction."""

    def __init__(self, config: DocOcrStudioConfig) -> None:
        self.config = config
        self._colab_bin: Optional[str] = None

    @property
    def colab_bin(self) -> str:
        if self._colab_bin is None:
            self._colab_bin = self.config.resolve_colab_bin()
        return self._colab_bin

    def _base_cmd(self) -> List[str]:
        cmd = [self.colab_bin]
        if self.config.auth_mode:
            cmd.extend(["--auth", self.config.auth_mode])
        if self.config.colab_state_config:
            cmd.extend(["--config", self.config.colab_state_config])
        return cmd

    def _subprocess_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        extra = [str(Path(sys.executable).resolve().parent), str(Path.home() / ".local" / "bin")]
        if os.name != "nt":
            extra.extend(["/opt/homebrew/bin", "/usr/local/bin"])
        parts = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
        for p in extra:
            if p and p not in parts:
                parts.insert(0, p)
        env["PATH"] = os.pathsep.join(parts)
        return env

    def _run_colab(
        self,
        args: List[str],
        *,
        stdin_text: Optional[str] = None,
        timeout: Optional[float] = None,
        check: bool = True,
        retry_transient: bool = False,
    ) -> CommandResult:
        cmd = self._base_cmd() + args
        eff_timeout = timeout if timeout is not None else self.config.control_timeout
        max_attempts = 3 if retry_transient else 1
        res = CommandResult(1, "", "")
        stream_logs = os.environ.get("COLAB_DOC_STREAM_LOGS") == "1"
        if stream_logs:
            print(f"[colab-cli] $ {_redact_args(args)}", flush=True)
        for attempt in range(max_attempts):
            try:
                if stream_logs and args and args[0] in {"exec", "new", "upload", "download"}:
                    proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        env=self._subprocess_env(),
                        bufsize=1,
                    )
                    if stdin_text is not None and proc.stdin is not None:
                        try:
                            proc.stdin.write(stdin_text)
                            proc.stdin.close()
                        except Exception:
                            pass
                    out_chunks: List[str] = []
                    err_chunks: List[str] = []

                    def _pump(pipe: Any, bucket: List[str], tag: str) -> None:
                        if pipe is None:
                            return
                        try:
                            for line in pipe:
                                bucket.append(line)
                                if not line.startswith(RESULT_SENTINEL):
                                    sys.stdout.write(f"{tag}{line}")
                                    sys.stdout.flush()
                                if "Connection was lost." in line:
                                    # google-colab-cli can hang after printing RuntimeError: Connection was lost.
                                    def _kill_if_hung() -> None:
                                        time.sleep(3.0)
                                        if proc.poll() is None:
                                            try:
                                                proc.kill()
                                            except Exception:
                                                pass

                                    threading.Thread(target=_kill_if_hung, daemon=True).start()
                        finally:
                            try:
                                pipe.close()
                            except Exception:
                                pass

                    t_out = threading.Thread(target=_pump, args=(proc.stdout, out_chunks, ""), daemon=True)
                    t_err = threading.Thread(target=_pump, args=(proc.stderr, err_chunks, "[stderr] "), daemon=True)
                    t_out.start()
                    t_err.start()
                    try:
                        rc = proc.wait(timeout=eff_timeout)
                    except subprocess.TimeoutExpired as exc:
                        proc.kill()
                        t_out.join(timeout=2.0)
                        t_err.join(timeout=2.0)
                        raise ColabDocError(
                            f"Colab CLI timed out after {eff_timeout:.0f}s: {_redact_args(args)}",
                            stdout="".join(out_chunks),
                            stderr="".join(err_chunks),
                        ) from exc
                    t_out.join(timeout=2.0)
                    t_err.join(timeout=2.0)
                    res = CommandResult(rc, "".join(out_chunks), "".join(err_chunks))
                else:
                    kw: Dict[str, Any] = {
                        "capture_output": True,
                        "text": True,
                        "timeout": eff_timeout,
                        "env": self._subprocess_env(),
                        "check": False,
                    }
                    if stdin_text is not None:
                        kw["input"] = stdin_text
                    else:
                        kw["stdin"] = subprocess.DEVNULL
                    proc = subprocess.run(cmd, **kw)
                    res = CommandResult(proc.returncode, proc.stdout or "", proc.stderr or "")
            except subprocess.TimeoutExpired as exc:
                raise ColabDocError(
                    f"Colab CLI timed out after {eff_timeout:.0f}s: {_redact_args(args)}",
                    stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                    stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
                ) from exc

            if res.returncode == 0:
                return res
            if attempt + 1 < max_attempts and _match_any(
                f"{res.stdout}\n{res.stderr}", _TRANSIENT_NET_PATTERNS
            ):
                time.sleep(1.5 * (attempt + 1))
                continue
            break

        if check and res.returncode != 0:
            detail = res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
            raise ColabDocError(
                f"Colab CLI failed ({_redact_args(args)}): {detail}",
                returncode=res.returncode,
                stdout=res.stdout,
                stderr=res.stderr,
            )
        return res

    @contextlib.contextmanager
    def _session_lock(self, session_name: str) -> Iterator[None]:
        self.config.state_dir.mkdir(parents=True, exist_ok=True)
        lock_file = self.config.state_dir / f"session_{_sanitize_slug(session_name, 48)}.lock"
        with lock_file.open("a+b") as fh:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            elif msvcrt is not None:
                fh.seek(0)
                if lock_file.stat().st_size == 0:
                    fh.write(b"\0")
                    fh.flush()
                    fh.seek(0)
                locked = False
                for _ in range(600):
                    try:
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError:
                        time.sleep(0.2)
                try:
                    yield
                finally:
                    if locked:
                        fh.seek(0)
                        try:
                            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                        except OSError:
                            pass
            else:
                yield

    def _sync_file(self, name: str) -> Path:
        self.config.state_dir.mkdir(parents=True, exist_ok=True)
        return self.config.state_dir / f"sync_{_sanitize_slug(name, 48)}.json"

    def _read_sync(self, name: str) -> Dict[str, Any]:
        p = self._sync_file(name)
        if not p.is_file():
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _write_sync(self, name: str, data: Dict[str, Any]) -> None:
        self._sync_file(name).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _clear_sync(self, name: str) -> None:
        p = self._sync_file(name)
        if p.is_file():
            p.unlink()

    def list_models(self, task: Optional[str] = None) -> Dict[str, Any]:
        return {
            "ok": True,
            "task_filter": (task or "all").lower(),
            "defaults": {
                "parse": self.config.default_parse_model,
                "ocr": self.config.default_ocr_model,
                "extract": self.config.default_extract_model,
            },
            "models": list_models_payload(task=task),
        }

    def doctor(self) -> Dict[str, Any]:
        report: Dict[str, Any] = {
            "ok": True,
            "colab_bin": None,
            "colab_version": None,
            "worker_script": str(self.config.worker_script),
            "worker_script_exists": self.config.worker_script.is_file(),
            "output_dir": str(self.config.output_dir),
            "state_dir": str(self.config.state_dir),
            "default_session": self.config.session_name,
            "default_gpu": self.config.gpu or "CPU",
            "default_high_mem": self.config.high_mem,
            "defaults": {
                "parse": self.config.default_parse_model,
                "ocr": self.config.default_ocr_model,
                "extract": self.config.default_extract_model,
            },
            "supported_model_count": len(DOC_MODELS),
            "auth_mode": self.config.auth_mode,
            "hf_token_configured": bool(self.config.resolve_hf_token()),
            "sessions_output": "",
            "usage_output": "",
            "errors": [],
            "warnings": [],
            "setup_steps": [],
        }
        if not report["hf_token_configured"]:
            report["warnings"].append(
                "HF_TOKEN is not set locally. All built-in Document Parsing, OCR, and Extraction presets are ungated and work without a token; set HF_TOKEN only if loading gated custom repos."
            )

        try:
            report["colab_bin"] = self.colab_bin
        except Exception as exc:
            report["ok"] = False
            report["errors"].append(str(exc))
            report["setup_steps"].append(
                "Install uv (https://docs.astral.sh/uv/) or `uv tool install google-colab-cli`."
            )
            return report

        ver = self._run_colab(["version"], check=False, timeout=20)
        if ver.returncode == 0:
            report["colab_version"] = ver.stdout.strip() or ver.stderr.strip()
        else:
            report["ok"] = False
            report["errors"].append(f"`colab version` failed: {ver.stderr.strip() or ver.stdout.strip()}")

        sess = self._run_colab(["sessions"], check=False, timeout=30, retry_transient=True)
        report["sessions_output"] = (sess.stdout + "\n" + sess.stderr).strip()
        if sess.returncode != 0:
            report["ok"] = False
            if _match_any(report["sessions_output"], _AUTH_ERR_PATTERNS) or "eof" in report["sessions_output"].lower():
                report["errors"].append("Google Colab CLI is not authenticated on this machine.")
                report["setup_steps"].append(
                    "Run `uvx --from google-colab-cli colab --auth oauth2 sessions` once in a terminal to complete Google OAuth sign-in."
                )
            else:
                report["errors"].append("`colab sessions` failed. Inspect `sessions_output` for details.")

        usage = self._run_colab(["usage"], check=False, timeout=30, retry_transient=True)
        if usage.returncode == 0:
            report["usage_output"] = (usage.stdout + "\n" + usage.stderr).strip()
        return report

    def list_sessions(self) -> Dict[str, Any]:
        res = self._run_colab(["sessions"], timeout=30, retry_transient=True)
        return {"ok": True, "output": (res.stdout + "\n" + res.stderr).strip()}

    def session_exists(self, session_name: Optional[str] = None) -> bool:
        name = session_name or self.config.session_name
        res = self._run_colab(["status", "-s", name], check=False, timeout=30, retry_transient=True)
        return res.returncode == 0 and not _match_any(f"{res.stdout}\n{res.stderr}", _STALE_PATTERNS)

    def status(
        self,
        session_name: Optional[str] = None,
        *,
        include_usage: bool = True,
        probe_remote: bool = False,
    ) -> Dict[str, Any]:
        name = session_name or self.config.session_name
        res = self._run_colab(["status", "-s", name], check=False, timeout=30, retry_transient=True)
        combined = (res.stdout + "\n" + res.stderr).strip()
        active = res.returncode == 0 and not _match_any(combined, _STALE_PATTERNS)
        out: Dict[str, Any] = {
            "ok": True,
            "session": name,
            "active": active,
            "status_output": combined,
            "default_gpu": self.config.gpu or "CPU",
            "defaults": {
                "parse": self.config.default_parse_model,
                "ocr": self.config.default_ocr_model,
                "extract": self.config.default_extract_model,
            },
            "output_dir": str(self.config.output_dir),
        }
        if include_usage:
            usage = self._run_colab(["usage"], check=False, timeout=30, retry_transient=True)
            if usage.returncode == 0:
                out["usage_output"] = (usage.stdout + "\n" + usage.stderr).strip()
        if active and probe_remote:
            try:
                out["remote_probe"] = self._execute_worker(name, {"action": "probe"}, wall_timeout=60.0)
            except Exception as exc:
                out["remote_probe_error"] = str(exc)
        return out

    def _provision_vm(
        self, *, name: str, gpu: Optional[str], tpu: Optional[str], high_mem: bool
    ) -> Tuple[str, List[Dict[str, Any]]]:
        attempts: List[Dict[str, Any]] = []
        if tpu:
            args = ["new", "-s", name, "--tpu", tpu] + (["--high-mem"] if high_mem else [])
            self._run_colab(args, timeout=max(self.config.control_timeout, 300.0))
            attempts.append({"target": f"TPU:{tpu}", "high_mem": high_mem, "ok": True})
            return f"TPU:{tpu}", attempts

        candidates = list(self.config.gpu_fallback_ladder) if gpu == "AUTO" else [(gpu, high_mem)]
        last_exc: Optional[ColabDocError] = None
        for cg, chm in candidates:
            args = ["new", "-s", name]
            if cg:
                args.extend(["--gpu", cg])
            if chm:
                args.append("--high-mem")
            try:
                self._run_colab(args, timeout=max(self.config.control_timeout, 300.0))
                attempts.append({"gpu": cg or "CPU", "high_mem": chm, "ok": True})
                return cg or "CPU", attempts
            except ColabDocError as exc:
                last_exc = exc
                attempts.append({"gpu": cg or "CPU", "high_mem": chm, "ok": False, "error": str(exc)[:260]})
                if gpu == "AUTO" and _match_any(f"{exc}\n{exc.stdout}\n{exc.stderr}", _CAPACITY_503_PATTERNS):
                    time.sleep(2.0)
                    continue
                raise
        raise last_exc or ColabDocError("Failed to allocate any Colab GPU.")

    def _ensure_worker(self, name: str, *, force: bool = False) -> None:
        wp = self.config.worker_script
        if not wp.is_file():
            raise FileNotFoundError(f"Worker script not found: {wp}")
        whash = _sha256_file(wp)
        st = self._read_sync(name)
        need_dirs = force or st.get("remote_root") != self.config.remote_root
        need_up = force or need_dirs or st.get("worker_sha256") != whash
        if need_dirs:
            code = (
                "import os\n"
                "r = os.environ['COLAB_DOC_REMOTE_ROOT']\n"
                "for s in ('', 'inputs', 'jobs', 'outputs'):\n"
                "    os.makedirs(os.path.join(r, s) if s else r, exist_ok=True)\n"
                "print('DIRS_OK')\n"
            )
            self._run_colab(
                ["exec", "-s", name, "--timeout", "60", "--env", f"COLAB_DOC_REMOTE_ROOT={self.config.remote_root}"],
                stdin_text=code,
                timeout=90,
            )
        if need_up:
            self._run_colab(["upload", "-s", name, str(wp), f"{self.config.remote_root}/worker.py"], timeout=120, retry_transient=True)
            st["remote_root"] = self.config.remote_root
            st["worker_sha256"] = whash
            st["synced_at"] = time.time()
            self._write_sync(name, st)

    def _execute_worker(self, name: str, job: Dict[str, Any], *, wall_timeout: float) -> Dict[str, Any]:
        jid = job.get("job_id") or uuid.uuid4().hex[:12]
        r_job = f"{self.config.remote_root}/jobs/job_{jid}.json"
        r_res = f"{self.config.remote_root}/jobs/result_{jid}.json"
        payload = dict(job)
        payload["job_id"] = jid
        payload["result_path"] = r_res

        with tempfile.TemporaryDirectory(prefix="colab_doc_job_") as tmpdir:
            lj = Path(tmpdir) / f"job_{jid}.json"
            lj.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            self._run_colab(["upload", "-s", name, str(lj), r_job], timeout=60, retry_transient=True)

            exec_args = [
                "exec",
                "-s",
                name,
                "--timeout",
                str(self.config.exec_idle_timeout),
                "--env",
                f"COLAB_DOC_REMOTE_ROOT={self.config.remote_root}",
                "--env",
                f"COLAB_DOC_JOB_PATH={r_job}",
                "--env",
                "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
                "--env",
                "HF_XET_HIGH_PERFORMANCE=1",
            ]
            tok = self.config.resolve_hf_token()
            if tok:
                exec_args.extend(["--env", f"HF_TOKEN={tok}"])
            res = self._run_colab(exec_args, stdin_text=_REMOTE_DISPATCH, timeout=wall_timeout, check=False)

            parsed = _extract_sentinel(res.stdout)
            if parsed is None:
                lr = Path(tmpdir) / f"result_{jid}.json"
                dl = self._run_colab(["download", "-s", name, r_res, str(lr)], check=False, timeout=60)
                if dl.returncode == 0 and lr.is_file():
                    parsed = json.loads(lr.read_text(encoding="utf-8"))

            if parsed is not None:
                if not parsed.get("ok"):
                    raise ColabDocError(
                        f"Remote doc/OCR worker error: {parsed.get('error', 'Unknown error')}",
                        returncode=res.returncode,
                        stdout=res.stdout,
                        stderr=res.stderr,
                        remote_traceback=str(parsed.get("traceback", "")),
                    )
                return parsed

            detail = res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
            raise ColabDocError(
                f"Remote Colab execution did not return structured result: {detail}",
                returncode=res.returncode,
                stdout=res.stdout,
                stderr=res.stderr,
            )

    def start_session(
        self,
        *,
        session_name: Optional[str] = None,
        gpu: Optional[str] = None,
        tpu: Optional[str] = None,
        high_mem: Optional[bool] = None,
        warmup: bool = False,
        model: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        force_recreate: bool = False,
    ) -> Dict[str, Any]:
        name = session_name or self.config.session_name
        cgpu = normalize_gpu(gpu) if gpu is not None else self.config.gpu
        ctpu = normalize_tpu(tpu) if tpu is not None else self.config.tpu
        chm = self.config.high_mem if high_mem is None else high_mem
        cmodel = normalize_doc_model(model) if model is not None else self.config.default_parse_model
        with self._session_lock(name):
            return self._start_unlocked(
                name=name,
                gpu=cgpu,
                tpu=ctpu,
                high_mem=chm,
                warmup=warmup,
                model=cmodel,
                params=params or {},
                force_recreate=force_recreate,
            )

    def _start_unlocked(
        self,
        *,
        name: str,
        gpu: Optional[str],
        tpu: Optional[str],
        high_mem: bool,
        warmup: bool,
        model: str,
        params: Dict[str, Any],
        force_recreate: bool,
    ) -> Dict[str, Any]:
        t0 = time.time()
        created = False
        alloc_gpu = gpu or (f"TPU:{tpu}" if tpu else "CPU")
        attempts: List[Dict[str, Any]] = []
        if force_recreate and self.session_exists(name):
            self._run_colab(["stop", "-s", name], check=False, timeout=60)
            self._clear_sync(name)
        if not self.session_exists(name):
            alloc_gpu, attempts = self._provision_vm(name=name, gpu=gpu, tpu=tpu, high_mem=high_mem)
            self._clear_sync(name)
            created = True
        self._ensure_worker(name, force=created)

        warm_res = None
        if warmup:
            merged = dict(self.config.default_params)
            merged.update(params)
            warm_res = self._execute_worker(
                name,
                {"action": "warmup", "model": model, "params": merged},
                wall_timeout=self.config.job_wall_timeout,
            )
        out: Dict[str, Any] = {
            "ok": True,
            "session": name,
            "created": created,
            "reused": not created,
            "gpu": alloc_gpu,
            "model": model,
            "worker_synced": True,
            "warmup": warm_res,
            "elapsed_seconds": round(time.time() - t0, 3),
        }
        if attempts:
            out["allocation_attempts"] = attempts
        return out

    def _run_remote_with_heal(
        self,
        *,
        name: str,
        gpu: Optional[str],
        model: str,
        merged: Dict[str, Any],
        allow_auto: bool,
        local_uploads: List[Tuple[str, Union[Path, str]]],
        job_builder: Any,
    ) -> Tuple[Dict[str, Any], bool]:
        recreated = False
        if not self.session_exists(name):
            if not allow_auto:
                raise ColabDocError(f"Session '{name}' is not active and auto_start is disabled.")
            self._start_unlocked(
                name=name,
                gpu=gpu,
                tpu=self.config.tpu,
                high_mem=self.config.high_mem,
                warmup=False,
                model=model,
                params=merged,
                force_recreate=False,
            )
            recreated = True

        remote_res: Optional[Dict[str, Any]] = None
        last_err: Optional[Exception] = None
        for attempt in range(2):
            try:
                if not recreated and attempt == 0:
                    self._ensure_worker(name, force=False)
                uploaded_map: Dict[str, str] = {}
                for key, local_p in local_uploads:
                    if isinstance(local_p, str):
                        uploaded_map[key] = local_p
                    else:
                        r_path = f"{self.config.remote_root}/inputs/{key}_{uuid.uuid4().hex[:8]}{local_p.suffix or '.bin'}"
                        self._run_colab(["upload", "-s", name, str(local_p), r_path], timeout=180, retry_transient=True)
                        uploaded_map[key] = r_path
                job_payload = job_builder(uploaded_map)
                remote_res = self._execute_worker(name, job_payload, wall_timeout=self.config.job_wall_timeout)
                break
            except ColabDocError as exc:
                last_err = exc
                is_worker = str(exc).startswith("Remote doc/OCR worker error:")
                if (
                    attempt == 0
                    and allow_auto
                    and not is_worker
                    and _match_any(f"{exc}\n{exc.stdout}\n{exc.stderr}", _STALE_PATTERNS)
                ):
                    self._start_unlocked(
                        name=name,
                        gpu=gpu,
                        tpu=self.config.tpu,
                        high_mem=self.config.high_mem,
                        warmup=False,
                        model=model,
                        params=merged,
                        force_recreate=True,
                    )
                    recreated = True
                    continue
                raise
        if remote_res is None:
            raise last_err or ColabDocError("Remote doc/OCR execution failed.")
        return remote_res, recreated

    # =========================================================================
    # Task 1: Document Parsing — PDF/DOCX/PPTX/HTML/Image -> Markdown/JSON/HTML
    # =========================================================================
    def parse(
        self,
        *,
        file_path: str,
        model: Optional[str] = None,
        output_dir: Optional[str] = None,
        output_name: Optional[str] = None,
        session_name: Optional[str] = None,
        gpu: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        reload_model: bool = False,
        auto_start: Optional[bool] = None,
        stop_after: bool = False,
    ) -> Dict[str, Any]:
        cmodel = normalize_doc_model(model, expected_task="parse") if model is not None else self.config.default_parse_model
        name = session_name or self.config.session_name
        cgpu = normalize_gpu(gpu) if gpu is not None else self.config.gpu
        allow_auto = self.config.auto_start if auto_start is None else auto_start
        out_dir = Path(os.path.expanduser(output_dir)).resolve() if output_dir else self.config.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        merged = dict(self.config.default_params)
        if params:
            merged.update(params)

        fmt, ext = _normalize_doc_ext(
            merged.get("output_format"),
            allowed=("markdown", "json", "html", "txt"),
            default="markdown",
        )
        merged["output_format"] = fmt

        jid = uuid.uuid4().hex[:10]
        ts = time.strftime("%Y%m%d_%H%M%S")
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="colab_doc_in_") as in_tmp:
            src = _resolve_doc_input(file_path, "Input document file", Path(in_tmp), default_ext=".pdf")
            if output_name:
                safe_name = os.path.basename(output_name.strip())
                if safe_name in {"", ".", ".."}:
                    raise ValueError(f"Invalid output_name: '{output_name}'")
                if not os.path.splitext(safe_name)[1]:
                    safe_name += ext
            else:
                safe_name = f"parse_{_sanitize_slug(cmodel, 16)}_{ts}_{_sanitize_slug(_input_stem(src), 18)}_{jid}{ext}"

            # Stage with .raw extension on Colab so Jupyter's Jupytext ContentsManager
            # never intercepts .md files during `colab download`.
            remote_out = f"{self.config.remote_root}/outputs/{jid}_{safe_name}.raw"
            with self._session_lock(name):
                remote_res, recreated = self._run_remote_with_heal(
                    name=name,
                    gpu=cgpu,
                    model=cmodel,
                    merged=merged,
                    allow_auto=allow_auto,
                    local_uploads=[("file", src)],
                    job_builder=lambda up: {
                        "action": "parse",
                        "job_id": jid,
                        "model": cmodel,
                        "file_path": up["file"],
                        "output_path": remote_out,
                        "params": merged,
                        "reload_model": reload_model,
                    },
                )
                local_out: Optional[Path] = None
                if remote_res.get("output_path"):
                    local_out = out_dir / safe_name
                    self._run_colab(
                        ["download", "-s", name, str(remote_res["output_path"]), str(local_out)],
                        timeout=180,
                        retry_transient=True,
                    )
                    _maybe_unwrap_jupytext(local_out)
                local_images_zip: Optional[Path] = None
                if remote_res.get("extracted_images_archive"):
                    local_images_zip = out_dir / f"{Path(safe_name).stem}_images.zip"
                    self._run_colab(
                        ["download", "-s", name, str(remote_res["extracted_images_archive"]), str(local_images_zip)],
                        timeout=180,
                        retry_transient=True,
                    )
                if stop_after:
                    self._run_colab(["stop", "-s", name], check=False, timeout=60)
                    self._clear_sync(name)

        return {
            "ok": True,
            "task": "parse",
            "model": cmodel,
            "output_format": fmt,
            "markdown": remote_res.get("markdown", ""),
            "text": remote_res.get("text", remote_res.get("markdown", "")),
            "truncated": bool(remote_res.get("truncated", False)),
            "full_char_count": remote_res.get("full_char_count"),
            "page_count": remote_res.get("page_count"),
            "table_count": remote_res.get("table_count", 0),
            "tables": remote_res.get("tables", []),
            "output_path": str(local_out) if local_out else None,
            "file_size_bytes": local_out.stat().st_size if (local_out and local_out.is_file()) else 0,
            "extracted_images_path": str(local_images_zip) if local_images_zip else None,
            "session": name,
            "session_created": recreated,
            "session_stopped": stop_after,
            "model_cache_hit": bool(remote_res.get("cache_hit", False)),
            "elapsed_seconds": round(time.time() - t0, 3),
            "remote_elapsed_seconds": remote_res.get("elapsed_seconds"),
            "remote_metadata": remote_res.get("metadata", {}),
            "remote_runtime": remote_res.get("runtime", {}),
            "next_step_hint": (
                f"Document parsed and saved locally to {local_out}. Call doc_stop_session when finished to stop Google Colab Compute Units billing."
                if (local_out and not stop_after)
                else "Document parsing complete."
            ),
        }

    # =========================================================================
    # Task 2: Vision-Language & High-Precision OCR — Image / PDF -> Text/MD/JSON
    # =========================================================================
    def ocr(
        self,
        *,
        file_path: str,
        model: Optional[str] = None,
        output_dir: Optional[str] = None,
        output_name: Optional[str] = None,
        session_name: Optional[str] = None,
        gpu: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        reload_model: bool = False,
        auto_start: Optional[bool] = None,
        stop_after: bool = False,
    ) -> Dict[str, Any]:
        cmodel = normalize_doc_model(model, expected_task="ocr") if model is not None else self.config.default_ocr_model
        name = session_name or self.config.session_name
        cgpu = normalize_gpu(gpu) if gpu is not None else self.config.gpu
        allow_auto = self.config.auto_start if auto_start is None else auto_start
        out_dir = Path(os.path.expanduser(output_dir)).resolve() if output_dir else self.config.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        merged = dict(self.config.default_params)
        if params:
            merged.update(params)

        fmt, ext = _normalize_doc_ext(
            merged.get("output_format"),
            allowed=("markdown", "json", "txt"),
            default="markdown",
        )
        merged["output_format"] = fmt

        jid = uuid.uuid4().hex[:10]
        ts = time.strftime("%Y%m%d_%H%M%S")
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="colab_doc_in_") as in_tmp:
            src = _resolve_doc_input(file_path, "Input image/PDF file", Path(in_tmp), default_ext=".png")
            if output_name:
                safe_name = os.path.basename(output_name.strip())
                if safe_name in {"", ".", ".."}:
                    raise ValueError(f"Invalid output_name: '{output_name}'")
                if not os.path.splitext(safe_name)[1]:
                    safe_name += ext
            else:
                safe_name = f"ocr_{_sanitize_slug(cmodel, 16)}_{ts}_{_sanitize_slug(_input_stem(src), 18)}_{jid}{ext}"

            remote_out = f"{self.config.remote_root}/outputs/{jid}_{safe_name}.raw"
            with self._session_lock(name):
                remote_res, recreated = self._run_remote_with_heal(
                    name=name,
                    gpu=cgpu,
                    model=cmodel,
                    merged=merged,
                    allow_auto=allow_auto,
                    local_uploads=[("file", src)],
                    job_builder=lambda up: {
                        "action": "ocr",
                        "job_id": jid,
                        "model": cmodel,
                        "file_path": up["file"],
                        "output_path": remote_out,
                        "params": merged,
                        "reload_model": reload_model,
                    },
                )
                local_out: Optional[Path] = None
                if remote_res.get("output_path"):
                    local_out = out_dir / safe_name
                    self._run_colab(
                        ["download", "-s", name, str(remote_res["output_path"]), str(local_out)],
                        timeout=180,
                        retry_transient=True,
                    )
                    _maybe_unwrap_jupytext(local_out)
                if stop_after:
                    self._run_colab(["stop", "-s", name], check=False, timeout=60)
                    self._clear_sync(name)

        return {
            "ok": True,
            "task": "ocr",
            "model": cmodel,
            "output_format": fmt,
            "text": remote_res.get("text", ""),
            "markdown": remote_res.get("markdown", remote_res.get("text", "")),
            "truncated": bool(remote_res.get("truncated", False)),
            "full_char_count": remote_res.get("full_char_count"),
            "page_count": remote_res.get("page_count"),
            "blocks": remote_res.get("blocks", []),
            "output_path": str(local_out) if local_out else None,
            "file_size_bytes": local_out.stat().st_size if (local_out and local_out.is_file()) else 0,
            "session": name,
            "session_created": recreated,
            "session_stopped": stop_after,
            "model_cache_hit": bool(remote_res.get("cache_hit", False)),
            "elapsed_seconds": round(time.time() - t0, 3),
            "remote_elapsed_seconds": remote_res.get("elapsed_seconds"),
            "remote_metadata": remote_res.get("metadata", {}),
            "remote_runtime": remote_res.get("runtime", {}),
            "next_step_hint": (
                f"OCR complete and saved locally to {local_out}. Call doc_stop_session when finished to stop Google Colab Compute Units billing."
                if (local_out and not stop_after)
                else "OCR complete."
            ),
        }

    # =========================================================================
    # Task 3: Structured JSON Extraction — Image / PDF + Schema -> Clean JSON
    # =========================================================================
    def extract(
        self,
        *,
        file_path: str,
        instruction: Optional[str] = None,
        schema: Optional[Dict[str, Any]] = None,
        model: Optional[str] = None,
        output_dir: Optional[str] = None,
        output_name: Optional[str] = None,
        session_name: Optional[str] = None,
        gpu: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        reload_model: bool = False,
        auto_start: Optional[bool] = None,
        stop_after: bool = False,
    ) -> Dict[str, Any]:
        cmodel = (
            normalize_doc_model(model, expected_task="extract")
            if model is not None
            else self.config.default_extract_model
        )
        name = session_name or self.config.session_name
        cgpu = normalize_gpu(gpu) if gpu is not None else self.config.gpu
        allow_auto = self.config.auto_start if auto_start is None else auto_start
        out_dir = Path(os.path.expanduser(output_dir)).resolve() if output_dir else self.config.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        merged = dict(self.config.default_params)
        if params:
            merged.update(params)

        jid = uuid.uuid4().hex[:10]
        ts = time.strftime("%Y%m%d_%H%M%S")
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="colab_doc_in_") as in_tmp:
            src = _resolve_doc_input(file_path, "Input image/PDF file", Path(in_tmp), default_ext=".png")
            if output_name:
                safe_name = os.path.basename(output_name.strip())
                if safe_name in {"", ".", ".."}:
                    raise ValueError(f"Invalid output_name: '{output_name}'")
                if not os.path.splitext(safe_name)[1]:
                    safe_name += ".json"
            else:
                safe_name = f"extract_{_sanitize_slug(cmodel, 16)}_{ts}_{_sanitize_slug(_input_stem(src), 18)}_{jid}.json"

            remote_out = f"{self.config.remote_root}/outputs/{jid}_{safe_name}.raw"
            with self._session_lock(name):
                remote_res, recreated = self._run_remote_with_heal(
                    name=name,
                    gpu=cgpu,
                    model=cmodel,
                    merged=merged,
                    allow_auto=allow_auto,
                    local_uploads=[("file", src)],
                    job_builder=lambda up: {
                        "action": "extract",
                        "job_id": jid,
                        "model": cmodel,
                        "file_path": up["file"],
                        "instruction": instruction,
                        "schema": schema,
                        "output_path": remote_out,
                        "params": merged,
                        "reload_model": reload_model,
                    },
                )
                local_out: Optional[Path] = None
                if remote_res.get("output_path"):
                    local_out = out_dir / safe_name
                    self._run_colab(
                        ["download", "-s", name, str(remote_res["output_path"]), str(local_out)],
                        timeout=180,
                        retry_transient=True,
                    )
                if stop_after:
                    self._run_colab(["stop", "-s", name], check=False, timeout=60)
                    self._clear_sync(name)

        return {
            "ok": True,
            "task": "extract",
            "model": cmodel,
            "extracted": remote_res.get("extracted"),
            "raw_text": remote_res.get("raw_text", ""),
            "json_valid": bool(remote_res.get("json_valid", True)),
            "page_count": remote_res.get("page_count"),
            "output_path": str(local_out) if local_out else None,
            "file_size_bytes": local_out.stat().st_size if (local_out and local_out.is_file()) else 0,
            "session": name,
            "session_created": recreated,
            "session_stopped": stop_after,
            "model_cache_hit": bool(remote_res.get("cache_hit", False)),
            "elapsed_seconds": round(time.time() - t0, 3),
            "remote_elapsed_seconds": remote_res.get("elapsed_seconds"),
            "remote_metadata": remote_res.get("metadata", {}),
            "remote_runtime": remote_res.get("runtime", {}),
            "next_step_hint": (
                f"Structured JSON saved locally to {local_out}. Call doc_stop_session when finished to stop Google Colab Compute Units billing."
                if (local_out and not stop_after)
                else "Structured JSON extraction complete."
            ),
        }

    def restart_kernel(self, session_name: Optional[str] = None) -> Dict[str, Any]:
        name = session_name or self.config.session_name
        with self._session_lock(name):
            res = self._run_colab(["restart-kernel", "-s", name], timeout=90, retry_transient=True)
        return {"ok": True, "session": name, "output": (res.stdout + "\n" + res.stderr).strip()}

    def stop_session(self, session_name: Optional[str] = None, *, stop_all: bool = False) -> Dict[str, Any]:
        if stop_all:
            res = self._run_colab(["stop", "--all"], timeout=90, check=False)
            for p in self.config.state_dir.glob("sync_*.json"):
                try:
                    p.unlink()
                except OSError:
                    pass
            return {"ok": res.returncode == 0, "stopped_all": True, "output": (res.stdout + "\n" + res.stderr).strip()}

        name = session_name or self.config.session_name
        with self._session_lock(name):
            res = self._run_colab(["stop", "-s", name], timeout=90, check=False)
            self._clear_sync(name)
        return {
            "ok": res.returncode == 0,
            "session": name,
            "stopped_all": False,
            "output": (res.stdout + "\n" + res.stderr).strip(),
        }
