"""Shared endpoint names, independent of YOLO IDs and pipeline imports."""

ENDPOINT_MODEL_NAMES = (
    'bidirectional', 'circles', 'coil', 'diamond', 'node', 'port',
    'rectangle', 'square', 't_shapes', 'terminal', 'triangle', 'y_branch',
)
ENDPOINT_CATEGORIES = frozenset(ENDPOINT_MODEL_NAMES) | {'Circle', 'T-shape'}
CIRCLE_CATEGORIES = frozenset({'Circle', 'circles'})
T_SHAPE_CATEGORIES = frozenset({'T-shape', 't_shapes'})


def endpoint_category(name):
    """Retain new names and support the previous two-class model by name."""
    return {'triend': 'T-shape', 'circlend': 'Circle'}.get(str(name), str(name))
