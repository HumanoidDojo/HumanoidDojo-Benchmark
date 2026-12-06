"""Resolve the Apartment H05 bedside table identified in Dataset.v3."""

BEAR = "H_doll_bed"
TABLE = "right_desk"
TABLETOP = "right_desk_top_collision"


def resolve_task(task):
    if task.get("id") != "H05" or task["objects"] == [BEAR, TABLE]:
        return task
    if task["objects"] != [BEAR, "left_desk"]:
        raise ValueError(f"Unrecognized H05 object binding: {task['objects']}")
    return {**task, "objects": [BEAR, TABLE]}


def resolve_rule(rule):
    if rule["id"] != "H05":
        return rule
    bindings = rule["bindings"]
    if bindings["scene"] != "reference_apartment" or bindings["object_ids"] not in (
        [BEAR, "left_desk"], [BEAR, TABLE]
    ):
        raise ValueError(f"Unrecognized H05 rule binding: {bindings}")
    return {
        **rule,
        "bindings": {
            **bindings,
            "object_ids": [BEAR, TABLE],
            "goal_geometry_reference": {**bindings["goal_geometry_reference"], "support_geom": TABLETOP},
            "binding_source": "Dataset.v3/Apartment/H05/provenance/episodes",
        },
    }
