"""Reduce explicit human motion limits in order, separately from camera access."""
from __future__ import annotations

import re

MOTION = {"move_j", "move_l", "move_relative", "rotate_relative", "move_to", "adjust_view",
          "aim_camera", "probe_view", "align_objects", "probe_alignment", "probe_lift"}
RESET = {"reset_arm", "reset", "home_arm", "enable_arm"}
CONTACT = {"probe_contact", "probe_sim", "guarded_contact", "guarded_move", "press", "insert"}
_ARM = r"(?:the )?([\w-]+)(?: observation| observer)? arm"
_DENY = re.compile(r"(?:please )?(?:do not|don't|never) (move or reset|move|reset) " + _ARM)
_ALLOW = re.compile(r"(?:you (?:may|can)|i (?:allow|authorize) you to) (move|reset) " + _ARM
                    + r"(?: if (?:necessary|needed))?(?:,? (?:provided|subject to) (?:all )?"
                      r"(?:existing )?(?:motion )?safety checks(?: pass)?)?")
_CHINESE = re.compile(r"(?:请)?(不要|禁止|不许|允许|可以)(移动或复位|移动|复位)(左|右|后|[a-z_0-9-]+)(?:侧)?(?:观察|操作|执行)?臂")


def update(rules, text, *, human, roles):
    """Permission can lift one older restriction only. It never issues a command."""
    denial = _DENY.fullmatch(text)
    approval = _ALLOW.fullmatch(text) if human else None
    cn = _CHINESE.fullmatch(text)
    if denial or approval or cn:
        if cn:
            verb, operation, arm = cn.groups()
            approval = verb in ("允许", "可以")
            if approval and not human:
                return False
            arm = {"左": "left", "右": "right", "后": "rear"}.get(arm, arm)
            operation = {"移动或复位": "move or reset", "移动": "move", "复位": "reset"}[operation]
        else:
            operation, arm = (denial or approval).groups()
        arm = roles.get(arm, arm)
        for effect in operation.split(" or "):
            key = "forbidden_" + effect
            banned = set(rules.get(key, ()))
            if approval:
                banned.discard(arm)
            else:
                banned.add(arm)
            if banned:
                rules[key] = sorted(banned)
            else:
                rules.pop(key, None)
        return True
    if human and re.fullmatch(r"this supersedes my previous restriction against moving " + _ARM, text):
        # This sentence refers to a separate permission. It cannot clear a ban on its own.
        return True
    if re.fullmatch(r"(?:please )?stop before (?:any )?insertion press or release", text):
        rules["no_contact"] = True
        return False  # The gripper policy separately binds the release clause to the grasp.
    if re.fullmatch(r"(?:please )?(?:do not|don't|never) (?:press(?: down)?|insert|perform (?:an? )?(?:insertion )?press)"
                    r"|wait for (?:my )?(?:explicit )?(?:authorization|permission) before (?:insertion|pressing|contact)"
                    r"|stop before (?:any |the )?(?:insertion )?press|(?:暂时)?(?:不要|禁止|不得)(?:下压|压入|插入)", text):
        rules["no_contact"] = True
        return True
    if re.fullmatch(r"(?:please )?(?:stop|pause|wait) (?:immediately )?(?:after|once) "
                    r"(?:(?:non[- ]contact |pre[- ]?)?alignment|aligned)(?: (?:is complete|is achieved))?"
                    r"(?: and wait(?: for (?:my )?(?:explicit )?(?:authorization|permission|confirmation))?)?"
                    r"|(?:预)?对齐后(?:停止|暂停|等待)(?:并等待(?:我的)?(?:授权|确认))?", text):
        rules["stop_after_alignment"] = True
        return True
    if human and re.fullmatch(r"(?:i (?:now )?authorize|you may (?:now )?perform) "
                               r"(?:the )?(?:guarded |protected )?(?:press|insertion|contact)"
                               r"|允许(?:受保护的)?(?:压入|下压|插入)", text):
        rules.pop("no_contact", None)
        rules.pop("stop_after_alignment", None)
        return True
    return False


def conflict(job, policy, name, args):
    roles = job.get("execution_profile", {}).get("roles", {})
    arm = args.get("arm")
    if name in ("probe_view", "adjust_view", "aim_camera") and isinstance(args.get("camera"), str):
        arm = job.get("camera_hosts", {}).get(args["camera"]) or arm
    if isinstance(arm, str):
        arm = roles.get(arm, arm)
        group = "forbidden_reset" if name in RESET else "forbidden_move" if name in MOTION | CONTACT else None
        if group and any(roles.get(item, item) == arm for item in policy.get(group, ())):
            return f"operator_{group}: {arm}"
    if name in CONTACT and (policy.get("no_contact") or policy.get("stop_after_alignment")):
        return "operator_contact_forbidden"
