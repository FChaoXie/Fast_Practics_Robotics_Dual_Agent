"""Offline inventory and optional read-only model access check. No hardware I/O."""
from importlib.util import find_spec
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from urllib.parse import quote
import json
import os
import sys

from .cell import Inventory, ROOT, read_cell
from .planning import JsonModel


def model_access(client):
    """An authenticated GET checks model availability without sending a task."""
    if client.endpoint.rstrip("/") != client.OPENAI_ENDPOINT:
        return "仅支持默认 OpenAI 地址的只读验证"
    try:
        req = Request("https://api.openai.com/v1/models/" + quote(client.model, safe=""))
        req.add_unredirected_header("Authorization", "Bearer " + client.api_key)
        with urlopen(req, timeout=12) as response:
            return "可访问" if json.load(response).get("id") == client.model else "返回的模型 ID 不匹配"
    except HTTPError as exc:
        return f"访问失败 HTTP {exc.code}"
    except Exception as exc:
        kind = type(getattr(exc, "reason", exc)).__name__
        return "未验证，当前环境无法解析 API 域名" if kind == "gaierror" else f"未验证，{kind}"


def diagnose(platform, catalog, verify_api=False):
    config, calibration = read_cell(platform)
    inv = Inventory(config, calibration)
    client = JsonModel()
    model_dir = Path(os.environ.get("HARNESS_MODEL_ROOT", ROOT / "models"))
    weights = {}
    for key, filename in (("sam3", "model.safetensors"), ("lingbot-depth", "model.pt")):
        file = model_dir / key / filename
        weights[key] = file.stat().st_size if file.is_file() else 0
    report = dict(platform=config["platform"], workcell_id=config["workcell_id"],
                  arms=inv.candidates("arm"), cameras=inv.candidates("camera"),
                  kinematics={k: inv.devices[k]["kinematics"] for k in inv.candidates("arm")
                              if "kinematics" in inv.devices[k]},
                  calibration=config.get("calibration"), reference_frame=config.get("reference_frame","world"),
                  python=sys.executable, tools_and_skills=len(catalog.specs),
                  modules={key: find_spec(key) is not None for key in
                           ("mujoco", "piper_sdk", "can", "pyrealsense2", "pyorbbecsdk",
                            "torch", "transformers", "huggingface_hub")},
                  mdm_source=(ROOT / ".vendor/lingbot-depth/mdm/model/v2.py").is_file(),
                  checkpoint_bytes=weights, model=client.model,
                  api_key_file_present=(ROOT / "apikey.txt").is_file())
    if verify_api:
        report["model_access"] = model_access(client)
    return report
