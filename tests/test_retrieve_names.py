import os

from cascade.cascade import Cascade
from distributed.utils import key_split_group

from helpers.mock import mock_args

ROOT_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)))


def _request_type(node) -> str:
    # payload is (func, args, kwargs); args[0] is a request dict, or a list of
    # request dicts for multi-source requests
    _, args, _ = node.payload
    request = args[0]
    if isinstance(request, list):
        types = {r["type"] for r in request}
        assert len(types) == 1
        request = request[0]
    return request["type"]


def test_retrieve_names_group_by_type():
    graph = Cascade.graph("extreme", mock_args(f"{ROOT_DIR}/templates/extreme.yaml"))
    sources = list(graph.sources())
    assert len(sources) > 0

    for node in sources:
        assert node.name.startswith("retrieve-"), node.name
        request_type = _request_type(node)
        assert key_split_group(node.name) == f"retrieve-{request_type}", node.name
