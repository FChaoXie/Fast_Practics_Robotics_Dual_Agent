"""Built-in tool contracts, independent of the MCP SDK and execution backends."""
from . import (
    artifacts, assembly, camera, coordinates, geometry,
    motion, perception, point_cloud, skills, workcell,
)
from ._base import TYPE_HELP


GROUPS = {
    "workcell": workcell.TOOLS,
    "camera": camera.TOOLS,
    "perception": perception.TOOLS,
    "coordinates": coordinates.TOOLS,
    "point_cloud": point_cloud.TOOLS,
    "geometry": geometry.TOOLS,
    "motion": motion.TOOLS,
    "assembly": assembly.TOOLS,
    "artifacts": artifacts.TOOLS,
    "skills": skills.TOOLS,
}


def _contracts(groups):
    return {
        name: {**spec, "example": {"tool": name, "args": spec["example"]}}
        for group in groups
        for name, spec in group.items()
    }


SPECS = _contracts(GROUPS.values())
WRITES = {
    *motion.TOOLS, "execute_steps", "create_tool", "create_skill",
    "publish_tool", "remember", "save_artifact",
}

# execute_steps wraps the session itself. Only the embedded planner uses inspect_image.
SESSION_SPECS = {name: spec for name, spec in SPECS.items() if name != "execute_steps"}
SESSION_SPECS.update(_contracts([artifacts.INTERNAL]))
