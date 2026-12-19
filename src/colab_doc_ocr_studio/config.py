"""Cross-platform configuration loader, Colab CLI discovery, and HF_TOKEN lookup for Colab Doc & OCR Studio."""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .models import (
    DEFAULT_EXTRACT_MODEL,
    DEFAULT_OCR_MODEL,
    DEFAULT_PARSE_MODEL,
    normalize_doc_model,
)

PACKAGE_ROOT = Path(__file__).resolve().parent

VALID_GPUS = {"T4", "L4", "G4", "A100", "H100"}
VALID_TPUS = {"V5E1", "V6E1"}
VALID_AUTH_MODES = {"oauth2", "adc"}

DEFAULT_AUTO_GPU_LADDER: Tuple[Tuple[str, bool], ...] = (
    ("L4", True),
    ("L4", False),
    ("A100", True),
    ("T4", True),
    ("T4", False),
)


def _clean_env_val(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    s = raw.strip()
    if not s or (s.startswith("{{") and s.endswith("}}")):
        return None
    return s


def _default_state_dir() -> Path:
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            return Path(local_app) / "colab-doc-ocr-studio" / "state"
    xdg_state = os.environ.get("XDG_STATE_HOME")
    if xdg_state:
        return Path(os.path.expanduser(xdg_state)) / "colab-doc-ocr-studio"
    return Path.home() / ".colab-doc-ocr-studio" / "state"


def _default_output_dir() -> Path:
    return Path.home() / "colab-doc-outputs"


def normalize_gpu(gpu: Optional[str]) -> Optional[str]:
    if gpu is None:
        return None
    cleaned = gpu.strip().upper()
    if not cleaned or cleaned in {"CPU", "NONE"}:
        return None
    if cleaned == "AUTO":
        return "AUTO"
    if cleaned not in VALID_GPUS:
        raise ValueError(
            f"Unsupported GPU '{gpu}'. Valid options: AUTO, {', '.join(sorted(VALID_GPUS))}, or CPU."
        )
    return cleaned


def normalize_tpu(tpu: Optional[str]) -> Optional[str]:
    if tpu is None:
        return None
    cleaned = tpu.strip().upper()
    if not cleaned or cleaned == "NONE":
        return None
    if cleaned not in VALID_TPUS:
        raise ValueError(f"Unsupported TPU '{tpu}'. Valid options: {', '.join(sorted(VALID_TPUS))}.")
    return cleaned


def parse_gpu_ladder(raw: Optional[str]) -> Tuple[Tuple[str, bool], ...]:
    cleaned = _clean_env_val(raw)
    if not cleaned:
        return DEFAULT_AUTO_GPU_LADDER
    ladder: List[Tuple[str, bool]] = []
    for item in cleaned.split(","):
        tok = item.strip()
        if not tok:
            continue
        if ":" in tok:
            gpu_part, flag_part = tok.split(":", 1)
            hm = flag_part.strip().lower() in {"1", "true", "hm", "high", "high-mem", "high_mem"}
        else:
            gpu_part, hm = tok, False
        norm = normalize_gpu(gpu_part)
        if norm and norm != "AUTO":
            ladder.append((norm, hm))
    return tuple(ladder) if ladder else DEFAULT_AUTO_GPU_LADDER


def discover_colab_bin(explicit: Optional[str] = None) -> str:
    candidates: List[str] = []
    exp = _clean_env_val(explicit)
    if exp:
        candidates.append(os.path.expanduser(exp))
    env_bin = _clean_env_val(os.environ.get("COLAB_BIN"))
    if env_bin:
        candidates.append(os.path.expanduser(env_bin))

    exe_dir = Path(sys.executable).resolve().parent
    exe_names = ("colab.exe", "colab.cmd", "colab") if os.name == "nt" else ("colab",)
    for name in exe_names:
        candidates.append(str(exe_dir / name))
        candidates.append(str(exe_dir / "Scripts" / name))

    which_hit = shutil.which("colab")
    if which_hit:
        candidates.append(which_hit)

    home = Path.home()
    if os.name == "nt":
        candidates.extend(
            [
                str(home / ".local" / "bin" / "colab.exe"),
                str(home / "AppData" / "Local" / "Programs" / "Python" / "Scripts" / "colab.exe"),
            ]
        )
    else:
        candidates.extend(
            [
                str(home / ".local" / "bin" / "colab"),
                "/opt/homebrew/bin/colab",
                "/usr/local/bin/colab",
                "/usr/bin/colab",
            ]
        )

    for path in candidates:
        if path and os.path.isfile(path) and (os.name == "nt" or os.access(path, os.X_OK)):
            return path

    raise FileNotFoundError(
        "Cannot find executable `colab` CLI. Run via `uvx` (bundles google-colab-cli automatically) "
        "or install via `uv tool install google-colab-cli`."
    )


def discover_hf_token(explicit_file: Optional[Path] = None) -> Optional[str]:
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = _clean_env_val(os.environ.get(env_key))
        if val:
            return val

    candidate_files: List[Path] = []
    if explicit_file is not None:
        candidate_files.append(explicit_file)
    env_token_file = _clean_env_val(os.environ.get("HF_TOKEN_FILE"))
    if env_token_file:
        candidate_files.append(Path(os.path.expanduser(env_token_file)))
    hf_home = _clean_env_val(os.environ.get("HF_HOME"))
    if hf_home:
        candidate_files.append(Path(os.path.expanduser(hf_home)) / "token")
    candidate_files.append(Path.home() / ".cache" / "huggingface" / "token")

    for path in candidate_files:
        try:
            if path.is_file():
                token = path.read_text(encoding="utf-8").strip()
                if token:
                    return token
        except OSError:
            continue
    return None


def _parse_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    cleaned = _clean_env_val(str(value))
    if cleaned is None:
        return default
    s = cleaned.lower()
    if s in {"1", "true", "yes", "on"}:
        return True
    if s in {"0", "false", "no", "off"}:
        return False
    return default


@dataclass
class DocOcrStudioConfig:
    """Runtime settings for Colab Doc & OCR Studio."""

    colab_bin: Optional[str] = None
    session_name: str = "colab-doc-ocr-studio"
    gpu: Optional[str] = "AUTO"
    tpu: Optional[str] = None
    high_mem: bool = True
    gpu_fallback_ladder: Tuple[Tuple[str, bool], ...] = DEFAULT_AUTO_GPU_LADDER
    auth_mode: str = "oauth2"
    colab_state_config: Optional[str] = None
    hf_token_file: Optional[Path] = None
    output_dir: Path = field(default_factory=_default_output_dir)
    state_dir: Path = field(default_factory=_default_state_dir)
    worker_script: Path = field(default_factory=lambda: PACKAGE_ROOT / "remote_worker.py")
    remote_root: str = "/content/colab_doc_ocr_studio_worker"
    default_parse_model: str = DEFAULT_PARSE_MODEL
    default_ocr_model: str = DEFAULT_OCR_MODEL
    default_extract_model: str = DEFAULT_EXTRACT_MODEL
    exec_idle_timeout: float = 480.0
    job_wall_timeout: float = 1800.0
    control_timeout: float = 180.0
    auto_start: bool = True
    default_params: Dict[str, Any] = field(default_factory=dict)

    def resolve_colab_bin(self) -> str:
        return discover_colab_bin(self.colab_bin)

    def resolve_hf_token(self) -> Optional[str]:
        return discover_hf_token(self.hf_token_file)

    def validate(self) -> "DocOcrStudioConfig":
        self.gpu = normalize_gpu(self.gpu)
        self.tpu = normalize_tpu(self.tpu)
        self.default_parse_model = normalize_doc_model(self.default_parse_model, expected_task="parse")
        self.default_ocr_model = normalize_doc_model(self.default_ocr_model, expected_task="ocr")
        self.default_extract_model = normalize_doc_model(self.default_extract_model, expected_task="extract")
        if self.gpu and self.gpu != "AUTO" and self.tpu:
            raise ValueError("Cannot specify both `gpu` and `tpu` at the same time.")
        if self.auth_mode not in VALID_AUTH_MODES:
            raise ValueError(
                f"Invalid auth_mode '{self.auth_mode}'. Must be one of: {', '.join(sorted(VALID_AUTH_MODES))}."
            )
        if not self.session_name or not self.session_name.strip():
            raise ValueError("`session_name` cannot be empty.")
        self.session_name = self.session_name.strip()
        if not self.remote_root.startswith("/"):
            raise ValueError("`remote_root` must be an absolute path on the Colab VM.")
        self.remote_root = self.remote_root.rstrip("/")
        if self.exec_idle_timeout < 0:
            raise ValueError("`exec_idle_timeout` must be >= 0.")
        if self.job_wall_timeout <= 0:
            raise ValueError("`job_wall_timeout` must be > 0.")
        return self


def load_config(config_path: Optional[str] = None) -> DocOcrStudioConfig:
    cfg = DocOcrStudioConfig()

    chosen_file: Optional[Path] = None
    explicit_cfg = _clean_env_val(config_path)
    if explicit_cfg:
        chosen_file = Path(os.path.expanduser(explicit_cfg)).resolve()
        if not chosen_file.is_file():
            raise FileNotFoundError(f"Config file not found: {chosen_file}")
    else:
        env_cfg = _clean_env_val(os.environ.get("COLAB_DOC_CONFIG"))
        if env_cfg:
            chosen_file = Path(os.path.expanduser(env_cfg)).resolve()
            if not chosen_file.is_file():
                raise FileNotFoundError(f"Config file not found: {chosen_file}")
        else:
            user_cfg = Path.home() / ".colab-doc-ocr-studio" / "config.json"
            if user_cfg.is_file():
                chosen_file = user_cfg

    if chosen_file:
        data = json.loads(chosen_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Config file must be a JSON object: {chosen_file}")
        if data.get("colab_bin"):
            cfg.colab_bin = str(data["colab_bin"])
        if data.get("session_name"):
            cfg.session_name = str(data["session_name"])
        if "gpu" in data:
            cfg.gpu = data["gpu"]
        if "tpu" in data:
            cfg.tpu = data["tpu"]
        if "high_mem" in data:
            cfg.high_mem = _parse_bool(data["high_mem"], cfg.high_mem)
        if data.get("gpu_fallback_ladder"):
            cfg.gpu_fallback_ladder = parse_gpu_ladder(str(data["gpu_fallback_ladder"]))
        if data.get("auth_mode"):
            cfg.auth_mode = str(data["auth_mode"]).strip().lower()
        if data.get("default_parse_model"):
            cfg.default_parse_model = str(data["default_parse_model"])
        if data.get("default_ocr_model"):
            cfg.default_ocr_model = str(data["default_ocr_model"])
        if data.get("default_extract_model"):
            cfg.default_extract_model = str(data["default_extract_model"])
        if data.get("output_dir"):
            cfg.output_dir = Path(os.path.expanduser(str(data["output_dir"]))).resolve()
        if data.get("state_dir"):
            cfg.state_dir = Path(os.path.expanduser(str(data["state_dir"]))).resolve()
        if data.get("remote_root"):
            cfg.remote_root = str(data["remote_root"])
        if isinstance(data.get("default_params"), dict):
            cfg.default_params = dict(data["default_params"])

    if _clean_env_val(os.environ.get("COLAB_BIN")):
        cfg.colab_bin = _clean_env_val(os.environ.get("COLAB_BIN"))
    if _clean_env_val(os.environ.get("COLAB_DOC_SESSION")) or _clean_env_val(os.environ.get("COLAB_SESSION")):
        cfg.session_name = (
            _clean_env_val(os.environ.get("COLAB_DOC_SESSION"))
            or _clean_env_val(os.environ.get("COLAB_SESSION"))
            or cfg.session_name
        )
    if _clean_env_val(os.environ.get("COLAB_GPU")) is not None:
        cfg.gpu = _clean_env_val(os.environ.get("COLAB_GPU"))
    if _clean_env_val(os.environ.get("COLAB_HIGH_MEM")) is not None:
        cfg.high_mem = _parse_bool(os.environ.get("COLAB_HIGH_MEM"), cfg.high_mem)
    if _clean_env_val(os.environ.get("COLAB_GPU_FALLBACK_ORDER")):
        cfg.gpu_fallback_ladder = parse_gpu_ladder(os.environ.get("COLAB_GPU_FALLBACK_ORDER"))
    if _clean_env_val(os.environ.get("COLAB_AUTH_MODE")):
        cfg.auth_mode = (_clean_env_val(os.environ.get("COLAB_AUTH_MODE")) or "oauth2").lower()
    if _clean_env_val(os.environ.get("COLAB_DOC_PARSE_MODEL")):
        cfg.default_parse_model = _clean_env_val(os.environ.get("COLAB_DOC_PARSE_MODEL")) or cfg.default_parse_model
    if _clean_env_val(os.environ.get("COLAB_DOC_OCR_MODEL")):
        cfg.default_ocr_model = _clean_env_val(os.environ.get("COLAB_DOC_OCR_MODEL")) or cfg.default_ocr_model
    if _clean_env_val(os.environ.get("COLAB_DOC_EXTRACT_MODEL")):
        cfg.default_extract_model = (
            _clean_env_val(os.environ.get("COLAB_DOC_EXTRACT_MODEL")) or cfg.default_extract_model
        )
    out_env = _clean_env_val(os.environ.get("COLAB_DOC_OUTPUT_DIR")) or _clean_env_val(
        os.environ.get("COLAB_OUTPUT_DIR")
    )
    if out_env:
        cfg.output_dir = Path(os.path.expanduser(out_env)).resolve()
    if _clean_env_val(os.environ.get("COLAB_STATE_DIR")):
        cfg.state_dir = Path(
            os.path.expanduser(_clean_env_val(os.environ.get("COLAB_STATE_DIR")) or "")
        ).resolve()

    return cfg.validate()
