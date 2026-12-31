"""Role substitution with a simulated backend and no device I/O."""
from unittest import TestCase

from harness import Journal, ToolSession, Workcell, read_cell
from harness.runtime.cell import Inventory


class RoleAliases(TestCase):
    def setUp(self):
        config, calibration = read_cell("sim")
        config["aliases"] = read_cell("piper")[0]["aliases"]
        self.cell = Workcell(config, calibration)
        self.addCleanup(self.cell.backend.close)
        db = Journal(":memory:")
        self.addCleanup(db.close)
        self.session = ToolSession(self.cell, journal=db)

    def test_status_uses_configured_roles_and_step_overrides_are_local(self):
        operator = {"tool": "check_arm_status", "args": {"arm": "$roles.operator"}}
        result = self.session.run_task({
            "goal": "Inspect both arms",
            "steps": [
                {**operator, "as": "rear_initial_status"},
                {**operator, "roles": {"operator": "left"}, "as": "other_status"},
                {**operator, "as": "rear_again"},
                {"tool": "check_arm_status", "args": {"arm": "$roles.observer"}, "as": "view_status"},
            ],
            "verification": {"id": "equals", "value": "$view_status.arm", "target": "left"},
        })
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(result.facts["rear_initial_status"]["arm"], "rear")
        self.assertEqual(result.facts["other_status"]["arm"], "left")
        self.assertEqual(result.facts["rear_again"]["arm"], "rear")
        self.assertFalse(self.cell.backend.writes)

    def test_skill_uses_same_defaults_as_planner_steps(self):
        self.session.create_skill(
            name="observer_status", effect="observer_status",
            steps=[{"tool": "check_arm_status", "args": {"arm": "$roles.observer"}}],
        )
        self.assertEqual(self.session.call_tool("observer_status")["arm"], "left")

    def test_defaults_do_not_reserve_devices_or_invent_missing_roles(self):
        inventory = Inventory(*read_cell("piper_left"))
        self.assertEqual(inventory.resolve_roles({"worker": {"kind": "arm"}}),
                         {"operator": "left", "worker": "left"})
        self.assertEqual(Inventory(*read_cell("replay")).resolve_roles(), {})
        with self.assertRaises(LookupError):
            inventory.resolve_roles({"worker": "left", "operator": "left"})
