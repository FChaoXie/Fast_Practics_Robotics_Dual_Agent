"""End-to-end protocol tests with a real stdio transport and MuJoCo."""
from contextlib import asynccontextmanager
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from mcp import ClientSession, StdioServerParameters, stdio_client


PUBLIC = """
get_workcell get_robot_state capture capture_multi get_camera segment depth locate
cloud region crop_cloud merge_clouds fit_plane fit_line estimate_obb to_world to_pixel
get_transform move_j move_l move_relative grip get_gripper adjust_view look_at
create_tool create_skill search_tools publish_tool
""".split()


class TestRobotMCP(unittest.IsolatedAsyncioTestCase):
    @asynccontextmanager
    async def connect(self, *args, store=None):
        store = store or self.enterContext(tempfile.TemporaryDirectory())
        env = {k: os.environ[k] for k in (
            "TMPDIR", "PYTHONPATH", "LD_LIBRARY_PATH", "MUJOCO_GL", "PYOPENGL_PLATFORM",
            "MESA_SHADER_CACHE_DISABLE", "LP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        ) if k in os.environ}
        server = StdioServerParameters(
            command=sys.executable, args=["-B", "-m", "robot_mcp", "--store", store, *args], env=env,
        )
        async with stdio_client(server) as streams, ClientSession(*streams) as client:
            await client.initialize()
            yield client

    async def test_read_only(self):
        async with self.connect("--generic") as client:
            tools = {t.name for t in (await client.list_tools()).tools}
            self.assertFalse(tools & {"move_l", "grip", "measure_assembly", "check_ram_edges"})
            for tool, args in [
                ("grip", {"arm": "operator", "width": .01}),
                ("execute_steps", {"steps": [{"tool": "grip"}]}),
                ("create_skill", {"name": "pick", "steps": [{"tool": "grip"}]}),
            ]:
                self.assertTrue((await client.call_tool(tool, args)).is_error)
            photo = await client.call_tool("capture", {"camera": "main"})
            self.assertEqual(len(photo.content), 1)
            self.assertTrue(photo.structured_content["result"].startswith("f_"))

    async def test_region_matches_point_cloud_pipeline(self):
        async with self.connect("--generic") as client:
            async def call(tool, **args):
                reply = await client.call_tool(tool, args)
                self.assertFalse(reply.is_error, reply.structured_content)
                return reply.structured_content["result"]

            frame = await call("capture", camera="main")
            lo, hi = [0.20, -0.10, 0.01], [0.42, -0.02, 0.05]
            region = await call("region", frame=frame, lo=lo, hi=hi)
            cloud = await call("cloud", frame=frame)
            crop = await call("crop_cloud", cloud=cloud, lower=lo, upper=hi)
            self.assertEqual(region["stats"], await call("cloud_stats", cloud=crop))
            self.assertEqual(region["stats"], await call("cloud_stats", cloud=region["roi"]))
            source = await call("artifact_source", ref=region["roi"])
            self.assertEqual(source["frames"][0]["frame"], frame)

    async def test_discovery_capture_motion_and_skill(self):
        async with self.connect("--images", "--allow-motion") as client:
            tools = {t.name for t in (await client.list_tools()).tools}
            self.assertFalse(set(PUBLIC) - tools)
            bad = await client.call_tool("move_j", {"arm": "operator", "q": [0]})
            self.assertTrue(bad.is_error)
            shot = await client.call_tool("capture_multi", {})
            self.assertEqual(len(shot.content), 4)
            frame = shot.structured_content["result"]["main"]
            self.assertEqual(shot.content[1].mime_type, "image/jpeg")
            motion = await client.call_tool("adjust_view", {"delta_rad": .02})
            self.assertEqual(motion.structured_content["result"]["preflight"]["status"], "previewed")
            camera = await client.call_tool("get_camera", {"frame": frame})
            self.assertTrue(camera.structured_content["result"]["stale"])
            skill = await client.call_tool("create_skill", {
                "name": "opening", "steps": [{"tool": "get_gripper", "args": {"arm": "operator"}}],
            })
            self.assertFalse(skill.is_error)
            self.assertIn("opening", {t.name for t in (await client.list_tools()).tools})
            self.assertAlmostEqual((await client.call_tool("opening", {})).structured_content["result"], .044)

    @unittest.skipUnless(shutil.which("bwrap") or Path(".agent_runtime/bwrap").exists(), "needs bubblewrap")
    async def test_publish_and_restore(self):
        store = self.enterContext(tempfile.TemporaryDirectory())
        async with self.connect(store=store) as client:
            tool = await client.call_tool("create_tool", {
                "name": "twice", "description": "Double a scalar", "params": {"x": "Number"},
                "inputs": {"x": "$args.x"}, "outputs": {"y": "scalar"},
                "code": "def compute(s, a): return {'y': 2 * s['x']}",
            })
            self.assertFalse(tool.is_error)
            published = await client.call_tool("publish_tool", {
                "name": "twice", "cases": [{"args": {"x": 2}, "expect": {"y": 4}}],
            })
            self.assertFalse(published.is_error)
        async with self.connect(store=store) as client:
            result = await client.call_tool("twice", {"x": 5})
            self.assertEqual(result.structured_content["result"], {"y": 10})
