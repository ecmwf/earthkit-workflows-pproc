import pytest

from cascade.graph import Graph, Node

from ppcascade.priority import last_step, task_priorities


def retrieve(*requests, **kwargs):
    return (lambda *a, **k: None, requests, kwargs)


def source(name, step=None, **extra):
    request = {"type": "pf", "param": "2t", **extra}
    if step is not None:
        request["step"] = step
    return Node(name, payload=retrieve(request))


def combine(name, *inputs):
    kwargs = {f"in{i}": node for i, node in enumerate(inputs)}
    return Node(name, payload=(lambda *a: None, (), {}), **kwargs)


@pytest.mark.parametrize(
    "step, expected",
    [
        (12, 12),
        ([6, 18, 12], 18),
        ("36", 36),
        ("0-24", 24),
        (None, 0),
        ("abc", 0),
    ],
)
def test_last_step_single_request(step, expected):
    src = source("src", step)
    assert last_step(combine("sink", src)) == expected


def test_last_step_missing_step_key():
    assert "step" not in source("src").payload[1][0]
    assert last_step(source("src")) == 0


def test_last_step_takes_max_over_sources():
    sink = combine("sink", source("a", 6), source("b", "0-24"), source("c", [3, 30]))
    assert last_step(sink) == 30


def test_last_step_multi_source_request():
    src = Node(
        "src",
        payload=retrieve([{"type": "em", "step": 12}, {"type": "pf", "step": "0-48"}]),
    )
    assert last_step(combine("sink", src)) == 48


def test_last_step_ignores_non_retrieve_sources():
    odd = [
        Node("none", payload=None),
        Node("notuple", payload="payload"),
        Node("noargs", payload=(print, (), {})),
        Node("badargs", payload=(print, ("x",), {})),
        Node("badlist", payload=(print, ([1, 2],), {})),
        Node("emptylist", payload=(print, ([],), {})),
    ]
    assert last_step(combine("sink", *odd)) == 0
    assert last_step(combine("sink", *odd, source("src", 9))) == 9


def test_last_step_sink_is_source():
    assert last_step(source("src", 15)) == 15


def test_task_priorities_forecast_retrieves_differ_by_step():
    srcs = [source(f"s{step}", step) for step in (6, 18, 12)]
    sink = combine("sink", *srcs)
    prio = task_priorities(Graph([sink]))
    assert prio == {"s6": -6, "s18": -18, "s12": -12, "sink": -18}


@pytest.mark.parametrize("step", ["0-24", ["0-24"]])
def test_task_priorities_climatology_uses_end_of_own_range(step):
    clim = source("clim", step, type="em")
    fc = source("fc", 48)
    prio = task_priorities(Graph([combine("sink", clim, fc)]))
    assert prio["clim"] == -24
    assert prio["fc"] == -48
    assert prio["sink"] == -48


def test_task_priorities_climatology_list_window():
    clim = source("clim", ["12-36"])
    prio = task_priorities(Graph([combine("sink", clim)]))
    assert prio["clim"] == -36


def test_task_priorities_shared_retrieve_gets_own_step():
    early = source("early", 12)
    shared = source("shared", 6)
    late = source("late", "0-48")
    mid_a = combine("mid_a", early, shared)
    mid_b = combine("mid_b", late, shared)
    sink_a = combine("sink_a", mid_a)
    sink_b = combine("sink_b", mid_b)

    graph = Graph([sink_b, sink_a])  # later window listed first on purpose
    prio = task_priorities(graph)

    assert set(prio) == {n.name for n in graph.nodes()}
    assert prio["shared"] == -6  # own step, not the earlier window's
    assert prio["early"] == -12
    assert prio["late"] == -48
    # non-source nodes keep the window-based value
    assert prio["mid_a"] == prio["sink_a"] == -12
    assert prio["mid_b"] == prio["sink_b"] == -48


def test_task_priorities_stepless_source_gets_window_value():
    stepless = source("stepless")
    odd = Node("odd", payload=None)
    early = combine("early", source("a", 12), stepless)
    late = combine("late", source("b", 48), stepless, odd)
    prio = task_priorities(Graph([late, early]))
    assert prio["stepless"] == -12  # earliest window containing it
    assert prio["odd"] == -48
    assert prio["a"] == -12
    assert prio["b"] == -48
    assert prio["early"] == -12
    assert prio["late"] == -48


def test_task_priorities_sink_in_other_sinks_subgraph():
    src_a = source("src_a", 24)
    inner = combine("inner", src_a)
    outer = combine("outer", inner, source("src_b", 72))
    prio = task_priorities(Graph([outer, inner]))
    assert prio == {"src_a": -24, "inner": -24, "src_b": -72, "outer": -72}


def test_task_priorities_no_steps():
    graph = Graph([combine("sink", Node("none", payload=None), source("src"))])
    assert task_priorities(graph) == {"none": 0, "src": 0, "sink": 0}
