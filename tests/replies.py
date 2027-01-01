"""Explicit R response fixtures for offline operator-decision tests."""


def human_choice(question, **fields):
    return dict(probes=[], question=question,
                blocker=dict(kind="choice", scope="current", requires_human=True,
                             reason="An operator choice is required.", missing=[question]), **fields)
