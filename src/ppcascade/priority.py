"""Dask task priorities derived from the forecast steps each task depends on.

Retrieves are prioritised by their own step (climatology by the end of its own
step range); all other tasks by the earliest window (sink) that needs them.
"""

import re

from cascade.graph import Graph

_WINDOW = re.compile(r"(\d+)-(\d+)")


def _steps(value) -> list[int]:
    """Steps contained in a request ``step`` value; unsupported values give none."""
    if isinstance(value, bool):
        return []
    if isinstance(value, int):
        return [value]
    if isinstance(value, str):
        value = value.strip()
        if value.isascii() and value.isdigit():
            return [int(value)]
        match = _WINDOW.fullmatch(value)
        if match:
            return [int(match.group(2))]
        return []
    if isinstance(value, (list, tuple)):
        return [step for item in value for step in _steps(item)]
    return []


def _request_steps(payload) -> list[int]:
    """Steps requested by a retrieve payload ``(func, (request,), kwargs)``."""
    if not isinstance(payload, tuple) or len(payload) < 2:
        return []
    args = payload[1]
    if not isinstance(args, (tuple, list)) or not args:
        return []
    request = args[0]
    if isinstance(request, dict):
        requests = [request]
    elif (
        isinstance(request, list)
        and request
        and all(isinstance(req, dict) for req in request)
    ):
        requests = request
    else:
        return []
    return [step for req in requests for step in _steps(req.get("step"))]


def last_step(sink) -> int:
    """Largest forecast step requested by any retrieve source below ``sink``.

    Returns 0 if no step is found.
    """
    steps = [
        step
        for source in Graph([sink]).sources()
        for step in _request_steps(source.payload)
    ]
    return max(steps, default=0)


def task_priorities(graph: Graph) -> dict[str, int]:
    """Map every node name of ``graph`` to a priority (higher runs first).

    A source node (no inputs) whose retrieve request has a parseable ``step``
    is prioritised by its own steps: ``-max(steps)``. A forecast retrieve for
    step 18 gets -18, and a climatology retrieve for ``"0-24"`` gets -24 (the
    end of its own step range), regardless of which windows share it.

    Every other node (non-source nodes, and sources without a parseable step)
    gets ``-min(last_step(sink))`` over the sinks whose subgraph contains it,
    so tasks needed by early windows run first.
    """
    last = [(last_step(sink), sink) for sink in graph.sinks]
    last.sort(key=lambda item: item[0])  # stable, ascending last step
    window: dict[str, int] = {}
    for step, sink in last:
        for node in Graph([sink]).nodes():
            window.setdefault(node.name, -step)

    prio: dict[str, int] = {}
    for node in graph.nodes():
        steps = [] if node.inputs else _request_steps(node.payload)
        prio[node.name] = -max(steps) if steps else window[node.name]
    return prio
