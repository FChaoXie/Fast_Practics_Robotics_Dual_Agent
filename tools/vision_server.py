"""Run an offline SAM3 and LingBot-Depth process for multiple CLI tasks."""
import argparse
import errno
import json
import os
import socketserver
import sys

from harness.learned_vision import _model_root, predict_local
from harness.vision_service import InferenceHandler, address, request


def main(argv=None):
    parser = argparse.ArgumentParser(description="在本机常驻 SAM3 和 LingBot-Depth，供本项目任务复用")
    parser.add_argument("--status", action="store_true", help="查看当前服务，不加载或推理")
    args = parser.parse_args(argv)
    if not sys.platform.startswith("linux"):
        parser.error("常驻服务需要 Linux")
    root = _model_root()
    if args.status:
        result = request(root)
        if result is None:
            print("未找到当前项目的本地视觉服务", file=sys.stderr)
            return 1
        print(json.dumps(result, ensure_ascii=False))
        return 0
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        # Reserve this project before loading either model. A concurrent start
        # must not allocate a duplicate set of GPU tensors.
        with socketserver.UnixStreamServer(address(root), InferenceHandler) as server:
            print("正在加载本地权重", root, flush=True)
            server.predict = predict_local
            server.status = {"pid": os.getpid(), "models": predict_local("load")}
            print("READY", json.dumps(server.status, ensure_ascii=False), flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        print("当前项目的视觉服务已启动，请用 --status 查询", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
