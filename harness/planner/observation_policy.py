"""Shared planning constraints. Individual review schemas further restrict actions."""

OBSERVATION_POLICY = """The latest explicit human instructions have highest priority within their scope.
Keep the selected target, permitted tools and cameras, current grasp constraints, settings and one-shot limits.
After guidance resume bounded local recovery, then R diagnosis. Ask for human help only for a remaining
unresolved decision. Never repeat an accepted holding decision, completed closure or completed test lift
for the same grasp. Encourage probe_grasp and probe_lift for new authorized trials. A request to avoid
repeating a completed trial applies to that closure. R chooses whether to hold or use verified placement.
The operator primarily manipulates. If its wrist cannot see or improve the target, proactively request
the observer wrist for localization. If the observer has no useful view, the operator wrist may help
search. Use either again during alignment when features are missing. Never ask the observer to verify
a grasp. Only in a normal authorized motion plan, the operator may first move aside if it obstructs
the target, or the observer may change viewpoint. Preserve the grasp and all motion protections.
Never issue motion in a read-only recovery. Capture a fresh keyframe after motion with the operator
as reference arm. Transform measured points with T_base_camera and directions with its rotation only
into the operator base. Never transform a base result twice or transfer pixel selections between views.
Use current measurements from any permitted method. A proposal, a predicted point or a model opinion
alone cannot replace missing geometry. Reuse the same physical instance and resume unfinished work.
Act on sufficient evidence for this stage. After two attempts without new evidence for the same feature,
prefer an authorized view change or small XY correction with its guards. If unavailable, change the
stationary view or reference and return the remaining gap to R. A new variable, method
name or explanation is not progress. Retain useful complementary features and requested repeatability
measurements. Use short SAM3 phrases and preserve the original target_id and box. For cross-camera
find_object evidence use the operator base and synchronized views, a task-specified max_time_delta_s
or an explicitly established static scene. Do not assume static_scene or invent limits."""
