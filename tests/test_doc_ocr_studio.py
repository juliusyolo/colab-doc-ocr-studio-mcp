"""Unit and fake-colab integration tests for Colab Doc & OCR Studio MCP."""

from __future__ import annotations

import ast
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from colab_doc_ocr_studio.config import DocOcrStudioConfig, parse_gpu_ladder  # noqa: E402
from colab_doc_ocr_studio.mcp_server import TOOL_DEFINITIONS, DocOcrMCPServer  # noqa: E402
from colab_doc_ocr_studio.models import DOC_MODELS, list_models_payload, normalize_doc_model  # noqa: E402
from colab_doc_ocr_studio import __version__, remote_worker  # noqa: E402


FAKE_COLAB_SCRIPT = r"""#!/usr/bin/env python3
import json, os, shutil, subprocess, sys
from pathlib import Path

STATE = Path(os.environ["FAKE_COLAB_STATE"])
STATE.mkdir(parents=True, exist_ok=True)
SESS_FILE = STATE / "sessions.json"
REMOTE = STATE / "remote"
REMOTE.mkdir(parents=True, exist_ok=True)

def load_s():
    return json.loads(SESS_FILE.read_text()) if SESS_FILE.is_file() else {}

def save_s(d):
    SESS_FILE.write_text(json.dumps(d))

def map_r(p):
    if str(p).startswith(str(REMOTE)):
        return Path(p)
    return REMOTE / p.lstrip("/")

args = sys.argv[1:]
while args and args[0] in ("--auth", "--config"):
    args = args[2:]

cmd = args[0] if args else ""
rest = args[1:]

if cmd == "version":
    print("google-colab-cli 0.8.0-fake")
    sys.exit(0)
if cmd == "usage":
    print("Compute Units Balance: 99.50")
    sys.exit(0)
if cmd == "sessions":
    print(json.dumps(load_s()))
    sys.exit(0)
if cmd == "status":
    name = rest[rest.index("-s") + 1]
    s = load_s()
    if name in s:
        print(f"Session {name} running ({s[name]})")
        sys.exit(0)
    print(f"Session not found: {name}", file=sys.stderr)
    sys.exit(1)
if cmd == "new":
    name = rest[rest.index("-s") + 1]
    gpu = rest[rest.index("--gpu") + 1] if "--gpu" in rest else "CPU"
    if gpu == "L4" and os.environ.get("FAKE_503_L4") == "1":
        print("HTTP 503 Service Unavailable: no backend capacity for L4", file=sys.stderr)
        sys.exit(1)
    s = load_s()
    s[name] = gpu
    save_s(s)
    print(f"Created {name} ({gpu})")
    sys.exit(0)
if cmd == "upload":
    src, dst = rest[-2], rest[-1]
    target = map_r(dst)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, target)
    print(f"Uploaded {src} -> {dst}")
    sys.exit(0)
if cmd == "download":
    src, dst = rest[-2], rest[-1]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(map_r(src), dst)
    print(f"Downloaded {src} -> {dst}")
    sys.exit(0)
if cmd == "exec":
    env = dict(os.environ)
    i = 0
    while i < len(rest):
        if rest[i] == "--env" and i + 1 < len(rest):
            k, v = rest[i + 1].split("=", 1)
            if k in ("COLAB_DOC_REMOTE_ROOT", "COLAB_DOC_JOB_PATH"):
                v = str(map_r(v))
            env[k] = v
            i += 2
        else:
            i += 1
    code = sys.stdin.read()
    jp = env.get("COLAB_DOC_JOB_PATH")
    if jp and os.path.isfile(jp):
        job = json.loads(Path(jp).read_text())
        for k in ("file_path", "output_path", "result_path"):
            if job.get(k) and str(job[k]).startswith("/content/"):
                job[k] = str(map_r(str(job[k])))
        Path(jp).write_text(json.dumps(job))
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    sys.exit(proc.returncode)
if cmd == "restart-kernel":
    print("Restarted kernel")
    sys.exit(0)
if cmd == "stop":
    if "--all" in rest:
        save_s({})
    else:
        name = rest[rest.index("-s") + 1]
        s = load_s()
        s.pop(name, None)
        save_s(s)
    print("Stopped")
    sys.exit(0)
print(f"Unknown cmd: {cmd}", file=sys.stderr)
sys.exit(2)
"""


class DocOcrStudioUnitTests(unittest.TestCase):
    def test_models_and_aliases(self) -> None:
        self.assertGreaterEqual(len(DOC_MODELS), 12)
        self.assertTrue(all(not spec.gated for spec in DOC_MODELS.values()))
        self.assertEqual(normalize_doc_model("docling-v2", expected_task="parse"), "docling")
        self.assertEqual(normalize_doc_model("marker-pdf", expected_task="parse"), "marker")
        self.assertEqual(normalize_doc_model("magic-pdf", expected_task="parse"), "mineru")
        self.assertEqual(normalize_doc_model("fitz", expected_task="parse"), "pymupdf4llm")
        self.assertEqual(normalize_doc_model("qwen-vl", expected_task="ocr"), "qwen2.5-vl-3b")
        self.assertEqual(normalize_doc_model("qwen-vl-7b", expected_task="extract"), "qwen2.5-vl-7b")
        self.assertEqual(normalize_doc_model("got-ocr", expected_task="ocr"), "got-ocr-2.0")
        self.assertEqual(normalize_doc_model("trocr-handwritten", expected_task="ocr"), "trocr-large-handwritten")
        self.assertEqual(normalize_doc_model("custom", expected_task="ocr"), "custom-vlm-ocr")
        self.assertEqual(normalize_doc_model("custom", expected_task="extract"), "custom-vlm-ocr")
        with self.assertRaises(ValueError):
            normalize_doc_model("docling", expected_task="ocr")
        with self.assertRaises(ValueError):
            normalize_doc_model("easyocr", expected_task="extract")

    def test_task_filter(self) -> None:
        parse_m = list_models_payload("parse")
        ocr_m = list_models_payload("ocr")
        ext_m = list_models_payload("extract")
        self.assertTrue(all("parse" in m["tasks"] for m in parse_m))
        self.assertTrue(all("ocr" in m["tasks"] for m in ocr_m))
        self.assertTrue(all("extract" in m["tasks"] for m in ext_m))
        self.assertIn("docling", [m["key"] for m in parse_m])
        self.assertIn("got-ocr-2.0", [m["key"] for m in ocr_m])
        self.assertIn("qwen2.5-vl-3b", [m["key"] for m in ext_m])

    def test_gpu_ladder(self) -> None:
        self.assertEqual(parse_gpu_ladder("L4:hm,T4"), (("L4", True), ("T4", False)))

    def test_remote_worker_helpers(self) -> None:
        # Zero local package imports check via AST
        src = (ROOT / "src" / "colab_doc_ocr_studio" / "remote_worker.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("colab_doc_ocr_studio"), f"Illegal import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, "Relative import not allowed in standalone remote_worker.py")
                mod = node.module or ""
                self.assertFalse(mod.startswith("colab_doc_ocr_studio"), f"Illegal import: {mod}")
        # Page range parser
        self.assertEqual(remote_worker._parse_page_indices("1-3,5", 10), [0, 1, 2, 4])
        self.assertEqual(remote_worker._parse_page_indices("all", 3), [0, 1, 2])
        # EasyOCR lang normalization
        self.assertEqual(remote_worker._normalize_easyocr_langs(["zh", "en", "zh-tw"]), ["ch_sim", "en", "ch_tra"])
        # JSON parsing from VLM fenced response
        obj, ok, err = remote_worker._parse_json_from_vlm('Here is the JSON:\n```json\n{"invoice_id": "INV-42", "total": 120.5,}\n```')
        self.assertTrue(ok, err)
        self.assertEqual(obj["invoice_id"], "INV-42")
        self.assertEqual(obj["total"], 120.5)
        # Markdown table extractor
        md = "# Title\n\n| A | B |\n|---|---|\n| 1 | 2 |\n"
        cnt, tbls = remote_worker._extract_markdown_tables(md)
        self.assertEqual(cnt, 1)
        self.assertEqual(len(tbls), 1)

    def test_manifest_matches_mcp_tools(self) -> None:
        manifest = json.loads((ROOT / "manifest.avemo.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schemaVersion"], "1")
        self.assertEqual(manifest["slug"], "colab-doc-ocr-studio")
        self.assertEqual(manifest["version"], __version__)
        self.assertLessEqual(len(manifest["summary"]), 240)
        self.assertLessEqual(len(manifest["tags"]), 10)
        m_actions = manifest["actions"]
        self.assertEqual(len(m_actions), 12)
        self.assertEqual(len(TOOL_DEFINITIONS), 12)
        self.assertEqual([a["name"] for a in m_actions], [t["name"] for t in TOOL_DEFINITIONS])
        for action, tool in zip(m_actions, TOOL_DEFINITIONS):
            self.assertIs(action["inputSchema"].get("additionalProperties"), False, action["name"])
            self.assertIs(tool["inputSchema"].get("additionalProperties"), False, tool["name"])
            self.assertEqual(
                set(action["inputSchema"].get("properties", {}).keys()),
                set(tool["inputSchema"].get("properties", {}).keys()),
                f"Schema properties mismatch for {action['name']}",
            )
            self.assertEqual(
                action["inputSchema"].get("required", []),
                tool["inputSchema"].get("required", []),
                f"Required fields mismatch for {action['name']}",
            )


class DocOcrStudioIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.fake_bin = self.base / "colab"
        self.fake_bin.write_text(FAKE_COLAB_SCRIPT, encoding="utf-8")
        self.fake_bin.chmod(self.fake_bin.stat().st_mode | stat.S_IXUSR)
        self.state = self.base / "fake_state"
        os.environ["FAKE_COLAB_STATE"] = str(self.state)
        os.environ["FAKE_503_L4"] = "1"
        self.cfg = DocOcrStudioConfig(
            colab_bin=str(self.fake_bin),
            session_name="doc-test",
            gpu="AUTO",
            output_dir=self.base / "outputs",
            state_dir=self.base / "state",
        ).validate()
        self.server = DocOcrMCPServer(self.cfg)
        self.sample_doc = self.base / "sample_invoice.pdf"
        self.sample_doc.write_bytes(b"%PDF-1.4\n%fake pdf payload for demo roundtrip\n")
        self.sample_img = self.base / "receipt.png"
        self.sample_img.write_bytes(b"\x89PNG\r\n\x1a\nfake png payload")

    def tearDown(self) -> None:
        os.environ.pop("FAKE_COLAB_STATE", None)
        os.environ.pop("FAKE_503_L4", None)
        self.tmp.cleanup()

    def _call(self, name: str, arguments: dict) -> dict:
        resp = self.server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
        )
        assert resp is not None
        return json.loads(resp["result"]["content"][0]["text"])

    def test_full_parse_ocr_extract_demo_roundtrip_and_503_fallback(self) -> None:
        # 1. MCP initialize & tools/list
        init_resp = self.server.handle_message({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}})
        assert init_resp is not None
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "colab-doc-ocr-studio-mcp")
        list_resp = self.server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        assert list_resp is not None
        self.assertEqual(len(list_resp["result"]["tools"]), 12)

        # 2. List models, doctor, sessions, status
        models = self._call("doc_list_models", {"task": "all"})
        self.assertTrue(models["ok"])
        self.assertEqual(len(models["models"]), len(DOC_MODELS))
        doc_rep = self._call("doc_doctor", {})
        self.assertTrue(doc_rep["ok"])
        sess_rep = self._call("doc_sessions", {})
        self.assertTrue(sess_rep["ok"])

        # 3. Start session (verifies L4 503 capacity fallback -> A100)
        st = self._call("doc_start_session", {"gpu": "AUTO", "wait_seconds": 30})
        self.assertTrue(st["ok"], st)
        self.assertEqual(st["gpu"], "A100")

        # 4. Status with remote probe
        status_rep = self._call("doc_status", {"probe_remote": True})
        self.assertTrue(status_rep["ok"])
        self.assertTrue(status_rep["active"])
        self.assertIn("remote_probe", status_rep)

        # 5. doc_parse demo -> downloads Markdown + table preview
        parsed = self._call(
            "doc_parse",
            {
                "file_path": str(self.sample_doc),
                "model": "demo",
                "pages": "1-2",
                "output_format": "markdown",
                "wait_seconds": 30,
            },
        )
        self.assertTrue(parsed["ok"], parsed)
        self.assertIn("DEMO PARSE", parsed["markdown"])
        self.assertEqual(parsed["page_count"], 1)
        self.assertEqual(parsed["table_count"], 1)
        self.assertTrue(Path(parsed["output_path"]).is_file())
        self.assertIn("Demo Parse Entry", Path(parsed["output_path"]).read_text(encoding="utf-8"))

        # 6. doc_ocr demo -> downloads JSON with text + blocks
        ocr_res = self._call(
            "doc_ocr",
            {
                "file_path": str(self.sample_img),
                "model": "demo",
                "format_mode": "markdown",
                "dpi": 200,
                "output_format": "json",
                "wait_seconds": 30,
            },
        )
        self.assertTrue(ocr_res["ok"], ocr_res)
        self.assertIn("DEMO OCR", ocr_res["text"])
        self.assertEqual(len(ocr_res["blocks"]), 1)
        self.assertTrue(Path(ocr_res["output_path"]).is_file())
        saved_ocr = json.loads(Path(ocr_res["output_path"]).read_text(encoding="utf-8"))
        self.assertIn("DEMO OCR", saved_ocr["text"])

        # 7. doc_extract demo with schema -> downloads clean JSON matching schema
        ext_schema = {
            "type": "object",
            "properties": {
                "vendor": {"type": "string"},
                "total": {"type": "number"},
                "paid": {"type": "boolean"},
            },
        }
        ext_res = self._call(
            "doc_extract",
            {
                "file_path": str(self.sample_doc),
                "instruction": "Extract vendor, total, and paid status",
                "schema": ext_schema,
                "model": "demo",
                "wait_seconds": 30,
            },
        )
        self.assertTrue(ext_res["ok"], ext_res)
        self.assertTrue(ext_res["json_valid"])
        self.assertEqual(set(ext_res["extracted"].keys()), {"vendor", "total", "paid"})
        self.assertTrue(Path(ext_res["output_path"]).is_file())
        saved_ext = json.loads(Path(ext_res["output_path"]).read_text(encoding="utf-8"))
        self.assertEqual(saved_ext, ext_res["extracted"])

        # 8. Job listing, cancel (on finished job), restart-kernel, stop_session
        jobs = self._call("doc_job_status", {})
        self.assertTrue(jobs["ok"])
        self.assertGreaterEqual(len(jobs["jobs"]), 4)
        cancel_res = self._call("doc_job_cancel", {"job_id": jobs["jobs"][0]["job_id"]})
        self.assertTrue(cancel_res["ok"])
        self.assertTrue(self._call("doc_restart_kernel", {})["ok"])
        self.assertTrue(self._call("doc_stop_session", {"stop_all": True})["ok"])

        # 9. Missing file error handling
        missing = self._call(
            "doc_parse",
            {"file_path": str(self.base / "does_not_exist.pdf"), "model": "demo", "wait_seconds": 30},
        )
        self.assertFalse(missing["ok"])
        self.assertIn("not found", missing["error"].lower())


if __name__ == "__main__":
    unittest.main()
