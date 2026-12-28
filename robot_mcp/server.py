"""Translate MCP requests to E's registered tools. Keep frames and point clouds local."""
import json

import anyio
from jsonschema import Draft202012Validator, ValidationError
from mcp import stdio_server, types
from mcp.server import NotificationOptions, Server

from dual_agent.motion import ACTIONS
from .schema import schema_for


BATCH = {
    "purpose": "按顺序执行显式步骤",
    "notes": "as 使用小写标识符，后续参数引用 $变量。返回末步结果，失败中止，已完成动作不回滚。",
    "parameters": {"steps": "Steps"},
    "returns": "last",
}
WRITES = {*ACTIONS, "execute_steps", "create_tool", "create_skill", "publish_tool", "remember", "save_artifact"}


def _tool(name, contract, *, dynamic=False):
    return types.Tool(
        name=name,
        description=f"{contract['purpose']}。{contract['notes']} 返回 {contract['returns']}",
        inputSchema=schema_for(name, contract),
        annotations=types.ToolAnnotations(readOnlyHint=not dynamic and name not in WRITES),
    )


def _previews(session, name, result):
    if name in ("capture_multi", "capture_after_move"):
        refs = {cam: session.sensors.get_rgb(fid) for cam, fid in result.items()}
    elif name == "capture":
        refs = {session.sensors.get_camera(result)["name"]: session.sensors.get_rgb(result)}
    elif name in ("get_rgb", "render_overlay"):
        refs = {"image": result}
    else:
        return {}
    return {
        cam: types.ImageContent(mimeType="image/jpeg", data=session.sensors.inspect_image(ref).split(",")[1])
        for cam, ref in refs.items()
    }


def _reply(data, images=(), *, error=False):
    text = types.TextContent(text=json.dumps(data, ensure_ascii=False, allow_nan=False))
    return types.CallToolResult(content=[text, *images], structuredContent=data, isError=error)


def build_server(session, *, images=False):
    registry = session.registry
    lock = anyio.Lock()

    def catalog():
        tools = {"execute_steps": _tool("execute_steps", BATCH)}
        for name, entry in registry.visible_entries():
            tools[name] = _tool(name, entry.contract, dynamic=entry.kind != "builtin")
        return tools

    tools = catalog()

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=list(tools.values()))

    def invoke(name, args):
        if name == "execute_steps":
            return session._execute_batch(args["steps"])
        return session._execute_batch([{"tool": name, "args": args}])

    async def call_tool(ctx, params):
        nonlocal tools
        name, args = params.name, params.arguments or {}
        session.trace.emit("mcp_call", name=name, request_id=ctx.request_id)
        if name not in tools:
            return _reply({"error": "unknown_tool", "name": name}, error=True)
        try:
            Draft202012Validator(tools[name].input_schema).validate(args)
            # A stop must be able to interrupt a running trajectory.
            if name == "stop_motion":
                return _reply({"result": session.stop_motion()})
            async with lock:
                count = len(registry.entries)
                try:
                    value = await anyio.to_thread.run_sync(invoke, name, args)
                finally:
                    # Earlier definitions survive a later step failing in the same batch.
                    if len(registry.entries) != count:
                        tools = catalog()
                        await ctx.session.send_tool_list_changed()
                previews = _previews(session, name, value) if images else {}
            data = {"result": value}
            if previews:
                data["images"] = list(previews)
            return _reply(data, previews.values())
        except ValidationError as exc:
            return _reply({"error": exc.message, "path": list(exc.path)}, error=True)
        except (ValueError, TypeError, RuntimeError, OSError) as exc:
            detail = {k: getattr(exc, k) for k in ("candidates", "step_index", "field") if hasattr(exc, k)}
            return _reply({"error": str(exc), **detail}, error=True)

    return Server(
        "dual-robot", version="1.0.0", on_list_tools=list_tools, on_call_tool=call_tool,
        instructions="One simulated workcell. Use metres and radians. Observe again after motion. "
                     "Never replay moves on a missing receipt. Image previews follow the images list.",
    )


async def serve(session, images):
    server = build_server(session, images=images)
    options = server.create_initialization_options(NotificationOptions(tools_changed=True))
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, options)
