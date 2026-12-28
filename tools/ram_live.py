"""Interactive MCP client. Each input line is a tool name and optional JSON arguments."""
import asyncio
from base64 import b64decode
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from mcp import ClientSession, StdioServerParameters, stdio_client


async def main():
    env = {k: os.environ[k] for k in (
        "STORE", "ROBOT_PREFIX", "PROJECT", "PYTHONPATH", "LD_LIBRARY_PATH", "TMPDIR",
        "MUJOCO_GL", "PYOPENGL_PLATFORM", "XDG_CACHE_HOME", "MESA_SHADER_CACHE_DISABLE",
        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "LP_NUM_THREADS", "PYTHONNOUSERSITE",
    ) if k in os.environ}
    server = StdioServerParameters(
        command=sys.executable, args=["-B", "-m", "robot_mcp", *sys.argv[1:]], env=env,
    )
    cache = Path(env["STORE"]) / "cache" / "mcp-images"
    cache.mkdir(parents=True, exist_ok=True)
    async with stdio_client(server) as streams, ClientSession(*streams) as client:
        info = await client.initialize()
        print(info.server_info.name, info.protocol_version, flush=True)
        while line := await asyncio.to_thread(sys.stdin.readline):
            name, _, args = line.strip().partition(" ")
            if name == "quit":
                break
            if name == "list":
                print(" ".join(t.name for t in (await client.list_tools()).tools), flush=True)
                continue
            try:
                reply = await client.call_tool(name, json.loads(args or "{}"))
                data = reply.structured_content or {"error": reply.content[0].text}
                for label, block in zip(data.get("images", []), reply.content[1:]):
                    path = cache / f"{uuid4().hex}.jpg"
                    path.write_bytes(b64decode(block.data))
                    data.setdefault("files", {})[label] = str(path)
                print(json.dumps(data, ensure_ascii=False), flush=True)
            except ValueError as exc:
                print(str(exc), file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
