"""Preserve the public flat imports and a single module identity after regrouping."""
from importlib import import_module
import sys

# CLI modules run with python -m and remain at the package root.
_MODULES = {
    "runtime": "cell session execution journal fact_store observations physical_state expressions",
    "planner": "advice exploration planning planning_context progress recipes",
    "operator": "operator_checks operator_commands operator_parameters operator_limits parameter_policy",
    "resilience": "failure_context recovery recovery_review supervision search_recovery",
    "grasp": "grasp_assessment grasp_features grasp_recovery holding_reports lift_measurement manipulation",
    "motion": "action_feedback alignment capsules contact_effects feedback_monitor inter_arm inter_arm_feedback kinematics motion_planner movement_tools",
    "perception": "active_view geometry keyframes vision visual_candidates",
    "perception.models": "learned_vision vision_service",
    "perception.segmentation": "segmentation_candidates segmentation_gallery segmentation_review segmentation_search",
    "registry": "catalog extensions tool_contracts tools",
    "skills": "assembly_tools cloud_tools compat_tools virtual_skills",
    "validation": "completion verification",
    "monitoring": "dashboard monitor_cameras",
    "analysis": "critic diagnostics report review_candidates",
}


def publish(package):
    for group, names in _MODULES.items():
        for name in names.split():
            module = import_module(f"{package}.{group}.{name}")
            sys.modules[f"{package}.{name}"] = module
            setattr(sys.modules[package], name, module)
