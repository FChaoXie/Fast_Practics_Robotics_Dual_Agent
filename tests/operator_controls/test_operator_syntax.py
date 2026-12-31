"""Whole-reply command parsing without a journal, planner or robot."""
from unittest import TestCase

from harness.operator.operator_commands import parse_command


class OperatorSyntaxTests(TestCase):
    def test_named_tools_default_to_a_single_step(self):
        for text, tool, values in (
            ("执行一次 probe_lift", "probe_lift", {}),
            ('执行 check_arm_status {"arm":"rear"}', "check_arm_status", {"arm": "rear"}),
            ("execute once capture camera=fixed", "capture", {"camera": "fixed"}),
            ("execute probe_lift lift_m=12mm arm=rear save=true", "probe_lift",
             {"lift_m": .012, "arm": "rear", "save": True}),
            ("execute custom_2 rateHz=5 option=Fast", "custom_2", {"rateHz": 5, "option": "Fast"}),
            ("execute capture {}", "capture", {}),
        ):
            with self.subTest(text=text):
                self.assertEqual(parse_command(text), dict(mode="once", tool=tool, values=values))

    def test_commands_for_current_step_do_not_select_another_tool(self):
        for text in ("继续执行", "确认继续执行", "confirm and continue", "Please execute"):
            self.assertEqual(parse_command(text), dict(mode="execute", values={}))
        for text in ("execute once camera=fixed", "execute once camera = fixed",
                     "camera=fixed and execute once", "执行一次 相机=fixed"):
            self.assertEqual(parse_command(text), dict(mode="once", values={"camera": "fixed"}))
        self.assertEqual(parse_command("execute once increase tolerance to 4 mm"),
                         dict(mode="once", values={"tolerance_m": .004}))
        self.assertEqual(parse_command("执行速度=25%"), dict(mode="edit", values={"speed_percent": 25}))

    def test_native_json_keeps_arguments_and_string_content(self):
        for text in ('{"lift_m":0.012}', 'set {"lift_m":0.012}', 'lift_m=12 mm'):
            self.assertEqual(parse_command(text), dict(mode="edit", values={"lift_m": .012}))
        self.assertEqual(parse_command('execute once {"lift_m":0.012}'),
                         dict(mode="once", values={"lift_m": .012}))
        result = parse_command('执行 example {"T_base_tcp":[[1,0],[0,1]],'
                               '"target":{"label":"test, part；one","ref":"$seg.instance_ref"},'
                               '"save":false,"optional":null}')
        self.assertEqual(result, dict(mode="once", tool="example", values={
            "T_base_tcp": [[1, 0], [0, 1]], "save": False, "optional": None,
            "target": {"label": "test, part；one", "ref": "$seg.instance_ref"}}))

    def test_scalar_types_and_dimensions(self):
        result = parse_command("max_samples=5 grip_effort_mNm=500 T_base_tcp=$pose.target save=false")
        self.assertEqual(result, dict(mode="edit", values=dict(
            max_samples=5, grip_effort_mNm=500, T_base_tcp="$pose.target", save=False)))
        self.assertIs(type(result["values"]["max_samples"]), int)
        self.assertIs(result["values"]["save"], False)
        for text in ("lift_m=3kg", "lift_m=2cm", "lift_m=3Nm", "max_samples=5mm",
                     "force=4N", "force=0.3", "contact_effort_nm=1N", "speed_percent=3mm"):
            with self.subTest(text=text):
                self.assertEqual(parse_command(text)["mode"], "error")

    def test_reject_duplicate_or_nonfinite_fields_and_malformed_argument_objects(self):
        for text in (
            "execute probe_lift lift_m=2mm lift_m=3mm", "max_samples=NaN", "lift_m=1e309",
            '{"lift_m":0.1,"lift_m":0.2}', '{"tolerance":"5mm","tolerance_m":0.006}',
            '{"target":{"id":1,"id":2}}', '{"steps":[{"tool":"capture"}]}', '{}',
            'execute example {"values":[Infinity]}', '{"values":[1e500]}', '{"lift_m":NaN}',
            'execute capture {"camera":"fixed"} trailing', 'execute capture {"camera":',
        ):
            with self.subTest(text=text):
                self.assertEqual(parse_command(text)["mode"], "error")

    def test_search_hints_questions_and_negations_are_not_local_execution(self):
        for text in ('{"search_hint":{"target":"RAM","direction":"above"}}',
                     "Should I execute capture?", "do not execute capture", "execute once?",
                     "execute not", "execute capture only if available", "请勿继续执行",
                     "不要执行一次 probe_lift", "可以执行一次 probe_lift 吗？", "执行一次 probe_lift？",
                     "I have checked the scene.", "/retry"):
            with self.subTest(text=text):
                self.assertIsNone(parse_command(text))
