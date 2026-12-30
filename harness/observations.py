"""Ephemeral array dependencies are recomputed from source observations on resume."""
import numpy as np


def transient(value):
    if isinstance(value, np.ndarray):
        return True
    if isinstance(value, dict):
        return any(transient(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return any(transient(v) for v in value)
    return False


def references(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from references(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from references(item)
    elif isinstance(value, str) and value.startswith("$") and not value.startswith("$$"):
        yield value[1:].split(".", 1)[0]
