import json
import unittest
from functools import partial

from dual_agent.contracts import TYPES
from dual_agent.motion import Motion
from dual_agent.registry import ToolRegistry
from dual_agent.session_vision import Sensors
from robot_mcp.schema import schema_for
from robot_mcp.tools import GROUPS, SESSION_SPECS, SPECS, TYPE_HELP, WRITES


class TestMcpSchema(unittest.TestCase):
    def test_catalog(self):
        names = [name for group in GROUPS.values() for name in group]
        self.assertCountEqual(names, SPECS.keys())
        self.assertEqual(SPECS.keys() - SESSION_SPECS.keys(), {"execute_steps"})
        self.assertEqual(SESSION_SPECS.keys() - SPECS.keys(), {"inspect_image"})
        self.assertLessEqual(WRITES, SPECS.keys())
        self.assertEqual(TYPE_HELP.keys(), TYPES)

    def test_all_contracts_are_serializable(self):
        for name, spec in SPECS.items():
            with self.subTest(name=name):
                schema = schema_for(name, spec)
                json.dumps(schema, allow_nan=False)
                self.assertEqual(set(schema["properties"]), set(spec["parameters"]))
                self.assertFalse(schema["additionalProperties"])
                self.assertTrue(all(p["description"] for p in schema["properties"].values()))

    def test_motion(self):
        registry = ToolRegistry(None)
        registry.add("move_l", Motion.move_l)
        contract = registry.resolve("move_l").contract
        schema = schema_for("move_l", contract)
        self.assertEqual(schema["required"], ["arm", "base_T_tcp"])
        props = schema["properties"]
        self.assertEqual(props["speed"]["default"], .03)
        self.assertEqual(props["arm"]["enum"], ["operator", "observer"])
        matrix, handle = props["base_T_tcp"]["anyOf"]
        self.assertEqual((matrix["minItems"], matrix["items"]["maxItems"]), (4, 4))
        self.assertRegex("a_0123456789abcdef", handle["pattern"])
        props["arm"]["enum"].clear()
        self.assertEqual(schema_for("move_l", contract)["properties"]["arm"]["enum"],
                         ["operator", "observer"])
        self.assertEqual(schema_for("grip", SPECS["grip"])["properties"]["arm"]["enum"], ["operator"])

    def test_optional_values_and_required_target(self):
        registry = ToolRegistry(None)
        registry.add("capture_multi", Sensors.capture_multi)
        capture = schema_for("capture_multi", registry.resolve("capture_multi").contract)
        self.assertEqual(capture["required"], [])
        cameras = capture["properties"]["cameras"]
        self.assertIsNone(cameras["default"])
        self.assertTrue(cameras["anyOf"][0]["uniqueItems"])
        for name in ("depth", "segment", "locate"):
            registry.add(name, partial(Sensors.visual, None, name))
            contract = registry.resolve(name).contract
            s = schema_for(name, contract)
            self.assertEqual("target" in s["required"], name != "depth")
            self.assertEqual("default" in s["properties"]["target"], name == "depth")
            self.assertEqual(contract["defaults"]["target"], "")
            self.assertEqual(s["properties"]["threshold"]["exclusiveMaximum"], 1)

    def test_dynamic_skill_and_publication(self):
        registry = ToolRegistry(None)
        registry.add("custom", lambda **kwargs: kwargs, kind="skill",
                     types={name.lower(): name for name in TYPES})
        schema = schema_for("custom", registry.resolve("custom").contract)
        self.assertEqual(len(schema["required"]), len(TYPES))
        self.assertEqual(schema["properties"]["vec6"]["minItems"], 6)
        self.assertEqual(schema["properties"]["clouds"]["maxItems"], 16)
        step = schema["properties"]["steps"]["items"]
        self.assertEqual(step["required"], ["tool"])
        self.assertIn("when", step["properties"])
        case = schema["properties"]["cases"]["items"]
        self.assertEqual(case["required"], ["args", "expect"])
