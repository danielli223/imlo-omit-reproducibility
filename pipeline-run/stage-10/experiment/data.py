"""Load and label the staged graph-coloring archive.

Use witness_vertex_order for explicit per-graph token order, or
witness_vertex_index_base for ascending contiguous integer token order.
Generic vertex lists declare membership. A SHA-256-bound --archive-binding
can declare vertex_index_base as the source's ascending token convention
or witness_vertex_order_field as the name of a source-confirmed ordered
list. The binding can also declare task and parsed_container.

The verification suite uses synthetic JSON. The staged file was not
available for inspection here. The inventory gate checks the protocol's
known graph count and required strata, with the staged digest reported
separately from the source revision declaration.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from config import (
    ARCHIVE_REVISION, ARCHIVE_URL, EXPECTED_GRAPH_COUNT, MODEL_IDS, ORDERS,
    REPEAT_NAMES, STRATA, STRATUM_DIMENSIONS,
)

GraphKey = tuple[str, str]
Vertex = int | str
Edge = tuple[int, int]
DeadlineCheck = Callable[[], None]
H3Group = Literal["newly_covered", "persistent", "ineligible", "unknown"]

_MISSING = object()
_ADAPTER_VERSION = "graph-coloring-json-v3"
_ASCII_WHITESPACE = " \t\n\r\v\f"
_INTEGER_TOKEN = re.compile(r"[+-]?[0-9]+")
_STRATUM = re.compile(r"([1-9][0-9]*)v([1-9][0-9]*)c")
_TASK_ALIASES = {
    "formal_math": "formal_math",
    "formal_mathematics": "formal_math",
    "formal_math_prompt": "formal_math",
    "formal": "formal_math",
    "math": "formal_math",
    "math_prompt": "formal_math",
    "mathematical": "formal_math",
    "informal": "natural_language",
    "natural_language": "natural_language",
    "natural": "natural_language",
    "plain_english": "natural_language",
    "english": "natural_language",
    "story": "story",
}
_TASK_FIELDS = ("task_category", "task", "prompt_type", "formulation", "category")
_GENERIC_TASK_LABELS = ("graph_coloring", "graph_colouring", "coloring", "colouring")
_FEASIBILITY_LABELS = {
    **dict.fromkeys(
        ("true", "yes", "1", "feasible", "colorable", "k_colorable", "satisfiable", "solvable"),
        True,
    ),
    **dict.fromkeys(
        ("false", "no", "0", "infeasible", "uncolorable", "not_colorable",
         "not_k_colorable", "unsatisfiable", "unsolvable"),
        False,
    ),
}
_FEASIBILITY_FIELDS = (
    "source_feasible", "source_colorable", "feasible", "is_feasible", "colorable",
    "is_colorable", "k_colorable", "is_k_colorable", "satisfiable", "is_satisfiable",
    "solvable", "is_solvable",
)
_FEASIBILITY_GROUPS = frozenset(
    ("feasible", "infeasible", "colorable", "uncolorable", "satisfiable", "unsatisfiable")
)
_PARSED_FIELDS = (
    "parsed", "parsed_response", "response_parsed", "parsed_output", "parsed_answer", "parsed_coloring",
)
_PARSED_CONTAINERS = ("parsed_responses", "parsed_outputs", "parsed_candidates")
_RESPONSE_CONTAINERS = ("responses", "candidates", "model_outputs", "outputs", "results", "models")
_COLLECTION_FIELDS = frozenset(("graphs", "records", "instances", "data"))
_METADATA_FIELDS = frozenset(("metadata", "provenance", "revision", "archive_revision"))
_EDGE_FIELDS = ("edges", "edge_list", "links")
_VERTEX_FIELDS = ("vertices", "vertex_labels", "node_labels", "nodes")
_SLOT_KEYS = frozenset((*MODEL_IDS, *REPEAT_NAMES, *(str(i) for i in range(len(REPEAT_NAMES)))))
_INFEASIBILITY_CLAIM = re.compile(
    r"(?:infeasible|impossible|unsatisfiable|uncolorable|not possible|"
    r"not colorable|not (?:k|[0-9]+)[ -]colou?rable|"
    r"no (?:valid |proper )?(?:colou?ring|solution)(?: exists)?|"
    r"no (?:valid |proper )?[0-9]+[ -]colou?ring(?: exists)?|"
    r"(?:the |this )?graph (?:is not |isn't )(?:k[ -]|[0-9]+[ -])?colou?rable)"
)


class InventoryError(ValueError):
    """The staged input fails the known frozen-cohort inventory checks."""


@dataclass(frozen=True, slots=True)
class GraphRecord:
    key: GraphKey
    nodes: int
    colors: int
    edges: tuple[Edge, ...]
    source_feasible: bool
    oracle_feasible: bool


@dataclass(frozen=True, slots=True)
class CandidateRecord:
    present: bool
    schema_ok: bool | None
    conflicts: int | None
    exact_valid: bool | None
    audit_reason: str | None


@dataclass(frozen=True, slots=True)
class Cohort:
    graphs: tuple[GraphRecord, ...]
    candidates: tuple[tuple[tuple[CandidateRecord, ...], ...], ...]


@dataclass(frozen=True, slots=True)
class OrderedSequence:
    graph_key: GraphKey
    model: str
    order: str
    M: int
    candidates: tuple[CandidateRecord, ...]
    prefix_supported: tuple[bool, ...]
    oracle_coverage: tuple[bool | None, ...]
    subset_union_sizes: tuple[int, ...]
    h3_group: H3Group


@dataclass(frozen=True, slots=True)
class _ArchiveBinding:
    task: str | None = None
    vertex_index_base: int | None = None
    parsed_container: str | None = None
    witness_vertex_order_field: str | None = None


@dataclass(frozen=True, slots=True)
class _SourceRecord:
    key: GraphKey
    vertices: tuple[Vertex, ...]
    edges: tuple[tuple[Vertex, Vertex], ...]
    colors: int
    task: str
    source_feasible: bool
    slots: tuple[tuple[object, ...], ...]


@dataclass(frozen=True, slots=True)
class _CandidateSource:
    location: str
    table: dict
    task: str | None
    explicitly_scoped: bool
    priority: int
    bare_is_parsed: bool


def _tag(value: str) -> str:
    return re.sub(r"[\s-]+", "_", value.strip().casefold())


def _field(layers: Iterable[dict], names: tuple[str, ...]) -> object:
    result = _MISSING
    for layer in layers:
        for name in names:
            if name in layer:
                value = layer[name]
                if result is not _MISSING and (type(value) is not type(result) or value != result):
                    raise ValueError(f"Conflicting archive fields for {names[0]!r}.")
                result = value
    return result


def _nonnegative_int(value: object, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer.")
    return value


def _index_base(value: object) -> int:
    if type(value) is not int or value not in (0, 1):
        raise ValueError("Vertex index base must be explicitly set to 0 or 1.")
    return value


def _graph_id(value: object) -> str:
    if type(value) is int:
        return str(value)
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError("Each graph needs a nonempty string or integer ID.")


def _source_feasibility(value: object) -> bool:
    if type(value) is bool:
        return value
    if type(value) is int and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and _tag(value) in _FEASIBILITY_LABELS:
        return _FEASIBILITY_LABELS[_tag(value)]
    raise ValueError("The source feasibility field has an unrecognized value.")


def _task_names(value: object) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    names = {}
    for key in value:
        task = _TASK_ALIASES.get(_tag(key))
        if task is not None:
            names[key] = task
    return names


def _declared_task(record, labels=None):
    tasks = set()
    for name in _TASK_FIELDS:
        if name not in record:
            continue
        raw = record[name]
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"Archive field {name!r} must be a nonempty category string.")
        value = _tag(raw)
        if value in _TASK_ALIASES:
            tasks.add(_TASK_ALIASES[value])
        elif value in _FEASIBILITY_LABELS:
            if labels is not None:
                labels.append(_FEASIBILITY_LABELS[value])
        elif value not in _GENERIC_TASK_LABELS:
            raise ValueError(f"Unrecognized task label in archive field {name!r}.")
    if len(tasks) > 1:
        raise ValueError("Conflicting archive task declarations.")
    return next(iter(tasks), None)


def _slot_task_view(value, task, location):
    if not isinstance(value, dict):
        return value
    branches = _task_names(value)
    if branches:
        value = _field((value,), tuple(key for key, label in branches.items() if label == task))
    if isinstance(value, dict):
        declared = _declared_task(value)
        if declared is not None and declared != task:
            raise ValueError(f"Conflicting task at {location}.")
    return value


def _repeat_slot(value: object, position: int) -> object:
    if value is _MISSING:
        return _MISSING
    if isinstance(value, list):
        return value[position] if position < len(value) else _MISSING
    if isinstance(value, dict):
        return _field((value,), (REPEAT_NAMES[position], str(position)))
    raise ValueError("An archive repeat table must be an object or a list.")


def _parsed_slot(value: object, task: str, bare_is_parsed: bool, location: str) -> object:
    value = _slot_task_view(value, task, location)
    if value is _MISSING:
        return _MISSING
    if isinstance(value, dict):
        parsed = _field((value,), _PARSED_FIELDS)
        if parsed is not _MISSING:
            return parsed
    if bare_is_parsed:
        return value
    raise ValueError(f"Present slot {location} lacks an explicit parsed field.")


def _candidate_sources(record, graph_task, binding):
    """Attach task evidence to each table before selecting any source."""
    scopes = [("record", record, graph_task, False)]
    for key, task in _task_names(record).items():
        branch = record[key]
        if not isinstance(branch, dict):
            raise ValueError(f"Graph task branch {key!r} must be an object.")
        if _declared_task(branch) not in (None, task):
            raise ValueError(f"Task metadata disagrees with graph branch {key!r}.")
        scopes.append((key, branch, task, True))

    if binding.parsed_container is None:
        families = ((_PARSED_CONTAINERS, True), (_RESPONSE_CONTAINERS, False))
    else:
        families = (((binding.parsed_container,), True),)

    sources = []
    known_tasks = {task for _, _, task, _ in scopes if task is not None}
    for path, scope, scope_task, named_scope in scopes:
        for priority, (names, bare_is_parsed) in enumerate(families):
            for name in names:
                if name not in scope:
                    continue
                table = scope[name]
                if name == "models" and isinstance(table, list) and not bare_is_parsed:
                    continue
                if not isinstance(table, dict):
                    raise ValueError(f"Candidate container {path}/{name} must be an object.")
                location = f"{path}/{name}"
                declared = _declared_task(table)
                if named_scope and declared not in (None, scope_task):
                    raise ValueError(f"Task metadata disagrees with enclosing branch at {location}.")
                table_task = declared if declared is not None else scope_task
                if declared is not None:
                    known_tasks.add(declared)
                if _SLOT_KEYS.intersection(table):
                    sources.append(_CandidateSource(
                        location, table, table_task, named_scope or declared is not None,
                        priority, bare_is_parsed,
                    ))
                for key, task in _task_names(table).items():
                    child = table[key]
                    child_path = f"{location}/{key}"
                    if not isinstance(child, dict):
                        raise ValueError(f"Candidate task branch {child_path} must be an object.")
                    if (named_scope and task != scope_task) or _declared_task(child) not in (None, task):
                        raise ValueError(f"Contradictory task scopes at {child_path}.")
                    known_tasks.add(task)
                    if _SLOT_KEYS.intersection(child):
                        sources.append(_CandidateSource(
                            child_path, child, task, True, priority, bare_is_parsed,
                        ))
        if binding.parsed_container is None and _SLOT_KEYS.intersection(scope):
            sources.append(_CandidateSource(path, scope, scope_task, named_scope, 2, False))
    return sources, known_tasks


def _candidate_slots(record, graph_task, binding):
    sources, known_tasks = _candidate_sources(record, graph_task, binding)
    task = graph_task
    if task is None:
        if "formal_math" in known_tasks:
            task = "formal_math"
        elif len(known_tasks) == 1:
            task = next(iter(known_tasks))
        else:
            raise ValueError("Graph requires an explicit task label or task-scoped candidate source.")

    matching = [source for source in sources if source.task == task]
    if matching:
        # Prefer a task declaration attached to the candidate source over
        # a graph-wide declaration inherited by an unscoped table.
        best = min((not source.explicitly_scoped, source.priority) for source in matching)
        matching = [
            source for source in matching
            if (not source.explicitly_scoped, source.priority) == best
        ]
    elif any(source.task is None for source in sources):
        raise ValueError(f"Unscoped candidate slots cannot be assigned to task {task!r}.")

    table = []
    for model in MODEL_IDS:
        slots = [_MISSING] * len(REPEAT_NAMES)
        for source in matching:
            model_path = f"{source.location}/{model}"
            model_repeats = _slot_task_view(source.table.get(model, _MISSING), task, model_path)
            if isinstance(model_repeats, dict) and "repeats" in model_repeats:
                model_repeats = _slot_task_view(model_repeats["repeats"], task, model_path)
            for position, repeat_name in enumerate(REPEAT_NAMES):
                location = f"{model_path}/{repeat_name}"
                model_major = _repeat_slot(model_repeats, position)
                repeat = _slot_task_view(_repeat_slot(source.table, position), task, location)
                if repeat is not _MISSING and not isinstance(repeat, dict):
                    raise ValueError(f"Archive repeat {source.location}/{repeat_name} must be a model object.")
                repeat_major = repeat.get(model, _MISSING) if isinstance(repeat, dict) else _MISSING
                for entry in (model_major, repeat_major):
                    parsed = _parsed_slot(entry, task, source.bare_is_parsed, location)
                    if parsed is _MISSING:
                        continue
                    current = slots[position]
                    if current is not _MISSING and (
                        type(parsed) is not type(current) or parsed != current
                    ):
                        raise ValueError(f"Conflicting parsed values for {location}.")
                    slots[position] = parsed
        table.append(tuple(slots))
    return task, tuple(table)


def _vertex_list(value, field):
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list of vertex labels.")
    labels = tuple(item.get("id") if isinstance(item, dict) else item for item in value)
    if any(type(label) not in (int, str) for label in labels):
        raise ValueError(f"{field} contains an invalid vertex label.")
    if len(set(labels)) != len(labels):
        raise ValueError(f"{field} contains duplicate vertex labels.")
    return labels


def _vertices_and_count(layers, stratum_nodes, binding):
    counts = [] if stratum_nodes is None else [stratum_nodes]
    memberships, orders = [], []
    for layer in layers:
        declared = _field((layer,), ("num_nodes", "n_nodes", "nnodes", "n"))
        if declared is not _MISSING:
            counts.append(_nonnegative_int(declared, "node count"))
        for name in _VERTEX_FIELDS:
            if name not in layer:
                continue
            value = layer[name]
            if isinstance(value, list):
                vertices = _vertex_list(value, name)
                memberships.append(set(vertices))
                counts.append(len(vertices))
            else:
                counts.append(_nonnegative_int(value, name))
        order_fields = {"witness_vertex_order": None}
        if binding.witness_vertex_order_field is not None:
            order_fields[binding.witness_vertex_order_field] = None
        for name in order_fields:
            if name in layer:
                order = _vertex_list(layer[name], name)
                orders.append(order)
                counts.append(len(order))

    generic_base = _field(layers, ("vertex_index_base", "index_base", "node_index_base"))
    explicit_base = _field(layers, ("witness_vertex_index_base",))
    if generic_base is not _MISSING:
        generic_base = _index_base(generic_base)
    token_base = binding.vertex_index_base
    if explicit_base is not _MISSING:
        explicit_base = _index_base(explicit_base)
        if token_base is not None and token_base != explicit_base:
            raise ValueError("Witness index base disagrees with the archive binding.")
        token_base = explicit_base

    if not counts or any(count != counts[0] for count in counts):
        raise ValueError("The graph has missing or inconsistent node counts.")
    nodes = counts[0]
    if generic_base is not _MISSING:
        memberships.append(set(range(generic_base, generic_base + nodes)))
    if token_base is not None:
        orders.append(tuple(range(token_base, token_base + nodes)))
    if not orders:
        raise ValueError("Graph requires explicit witness token order or a bound source convention.")
    vertex_order = orders[0]
    if any(order != vertex_order for order in orders[1:]):
        raise ValueError("Declared witness token orders disagree.")
    if any(membership != set(vertex_order) for membership in memberships):
        raise ValueError("Witness token order disagrees with graph vertex membership.")
    return vertex_order, nodes


def _edge_endpoints(value: object) -> tuple[Vertex, Vertex]:
    pair = (
        (value["source"], value["target"])
        if isinstance(value, dict) and {"source", "target"} <= value.keys()
        else value
    )
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError("Each edge must have exactly two endpoints.")
    left, right = pair
    if type(left) not in (int, str) or type(right) not in (int, str):
        raise ValueError("Vertex labels must be strings or integers.")
    return left, right


def _normalize_source_record(record, stratum_hint, id_hint, task_hint, feasible_hint, binding):
    graph = record.get("graph", _MISSING)
    layers = (record, graph) if isinstance(graph, dict) else (record,)
    source_id = _field((record,), ("id", "graph_id", "instance_id"))
    graph_id = _graph_id(id_hint if source_id is _MISSING else source_id)
    if id_hint is not None and graph_id != id_hint:
        raise ValueError("Graph ID disagrees with its enclosing archive key.")

    declared_stratum = _field(layers, ("stratum", "graph_stratum", "graph_type"))
    stratum = stratum_hint if declared_stratum is _MISSING else declared_stratum
    if stratum_hint is not None and stratum != stratum_hint:
        raise ValueError("Graph stratum disagrees with its enclosing archive key.")
    match = _STRATUM.fullmatch(stratum) if isinstance(stratum, str) else None
    if stratum is not None and match is None:
        raise ValueError("A stratum must use the source convention such as 7v3c.")

    colors = _field(layers, ("colors", "num_colors", "n_colors", "ncolors", "k"))
    stratum_nodes = None
    if match is not None:
        stratum_nodes, stratum_colors = map(int, match.groups())
        if colors is _MISSING:
            colors = stratum_colors
        if colors != stratum_colors:
            raise ValueError(f"Color count disagrees with stratum {stratum!r}.")
    colors = _nonnegative_int(colors, "color count")
    vertices, nodes = _vertices_and_count(layers, stratum_nodes, binding)
    if stratum is None:
        stratum = f"{nodes}v{colors}c"
        if not _STRATUM.fullmatch(stratum):
            raise ValueError("Declared graph dimensions do not identify a source stratum.")

    raw_edges = _field(layers, _EDGE_FIELDS)
    if isinstance(graph, list):
        if raw_edges is not _MISSING and raw_edges != graph:
            raise ValueError("The graph declares different edge lists.")
        raw_edges = graph
    if not isinstance(raw_edges, list):
        raise ValueError("The graph must contain a structured edge list.")
    edges = tuple(_edge_endpoints(edge) for edge in raw_edges)

    labels = [] if feasible_hint is None else [feasible_hint]
    for layer in layers:
        labels.extend(_source_feasibility(layer[name]) for name in _FEASIBILITY_FIELDS if name in layer)
    declared_task = _declared_task(record, labels)
    if not labels or any(label != labels[0] for label in labels):
        raise ValueError("Each graph requires an unambiguous source feasibility label.")
    declared_tasks = {value for value in (task_hint, declared_task, binding.task) if value is not None}
    if len(declared_tasks) > 1:
        raise ValueError("Graph task disagrees with its enclosing task or archive binding.")
    graph_task = next(iter(declared_tasks), None)
    task, slots = _candidate_slots(record, graph_task, binding)
    return _SourceRecord((stratum, graph_id), vertices, edges, colors, task, labels[0], slots)


def iter_archive_records(
    decoded_json: object, binding: _ArchiveBinding = _ArchiveBinding(),
) -> Iterator[_SourceRecord]:
    """Yield graph records from recognized staged JSON containers."""
    def walk(node, stratum=None, id_hint=None, task=None, feasible=None):
        if isinstance(node, list):
            if id_hint is not None:
                raise ValueError("A graph ID must identify one graph record.")
            for child in node:
                yield from walk(child, stratum, None, task, feasible)
            return
        if not isinstance(node, dict):
            raise ValueError("An archive collection must contain graph objects.")
        graph = node.get("graph")
        if (
            any(name in node for name in _EDGE_FIELDS)
            or isinstance(graph, list)
            or (isinstance(graph, dict) and any(name in graph for name in _EDGE_FIELDS))
        ):
            yield _normalize_source_record(node, stratum, id_hint, task, feasible, binding)
            return
        if id_hint is not None:
            raise ValueError(f"Graph {id_hint!r} has no recognized edge list.")
        for key, value in node.items():
            if key in _METADATA_FIELDS:
                continue
            normalized = _tag(key)
            if key in _COLLECTION_FIELDS:
                yield from walk(value, stratum, None, task, feasible)
            elif stratum is None and _STRATUM.fullmatch(key):
                yield from walk(value, key, None, task, feasible)
            elif task is None and normalized in _TASK_ALIASES:
                yield from walk(value, stratum, None, _TASK_ALIASES[normalized], feasible)
            elif feasible is None and normalized in _FEASIBILITY_GROUPS:
                yield from walk(value, stratum, None, task, _FEASIBILITY_LABELS[normalized])
            else:
                yield from walk(value, stratum, key, task, feasible)

    records = walk(decoded_json)
    first = next(records, None)
    if first is None:
        raise ValueError("The archive contains no graph records in a recognized layout.")
    yield first
    yield from records


def canonicalize_graph(
    node_spec: int | Iterable[Vertex], raw_edges: Iterable[tuple[Vertex, Vertex]],
) -> tuple[dict[Vertex, int], tuple[Edge, ...]]:
    """Preserve witness token order and assign stable undirected edge bits."""
    vertices = (
        tuple(range(_nonnegative_int(node_spec, "node count")))
        if type(node_spec) is int
        else tuple(node_spec)
    )
    if any(type(vertex) not in (int, str) for vertex in vertices):
        raise ValueError("Vertex labels must be strings or integers.")
    vertex_map = {vertex: index for index, vertex in enumerate(vertices)}
    if len(vertex_map) != len(vertices):
        raise ValueError("The graph declares duplicate vertex labels.")
    edges = set()
    for edge in raw_edges:
        left, right = _edge_endpoints(edge)
        if left not in vertex_map or right not in vertex_map:
            raise ValueError("An edge references an undeclared vertex.")
        u, v = vertex_map[left], vertex_map[right]
        canonical = (min(u, v), max(u, v))
        if canonical in edges:
            raise ValueError("Duplicate undirected edge.")
        edges.add(canonical)
    return vertex_map, tuple(sorted(edges))


def is_k_colorable(N: int, colors: int, edges: Iterable[Edge]) -> bool:
    """Decide feasibility by deterministic saturation-order backtracking."""
    _nonnegative_int(N, "node count")
    _nonnegative_int(colors, "color count")
    adjacent = [0] * N
    for u, v in edges:
        if not 0 <= u < N or not 0 <= v < N:
            raise ValueError("A canonical edge endpoint is outside the graph.")
        if u == v:
            return False
        adjacent[u] |= 1 << v
        adjacent[v] |= 1 << u
    if N == 0 or colors == 0:
        return N == 0

    palette = (1 << min(colors, N)) - 1
    assigned = [-1] * N
    degrees = [neighbors.bit_count() for neighbors in adjacent]

    def search(uncolored: int, used_colors: int) -> bool:
        if not uncolored:
            return True
        remaining = uncolored
        best_rank = (-1, -1, -N)
        best_vertex = -1
        best_forbidden = 0
        while remaining:
            vertex_bit = remaining & -remaining
            remaining ^= vertex_bit
            vertex = vertex_bit.bit_length() - 1
            neighbors = adjacent[vertex] & ~uncolored
            forbidden = 0
            while neighbors:
                neighbor_bit = neighbors & -neighbors
                neighbors ^= neighbor_bit
                forbidden |= 1 << assigned[neighbor_bit.bit_length() - 1]
            rank = (forbidden.bit_count(), degrees[vertex], -vertex)
            if rank > best_rank:
                best_rank, best_vertex, best_forbidden = rank, vertex, forbidden

        available = palette & ~best_forbidden
        unused = available & ~used_colors
        available = (available & used_colors) | (unused & -unused)
        next_uncolored = uncolored ^ (1 << best_vertex)
        while available:
            color_bit = available & -available
            available ^= color_bit
            assigned[best_vertex] = color_bit.bit_length() - 1
            if search(next_uncolored, used_colors | color_bit):
                return True
            assigned[best_vertex] = -1
        return False

    return search((1 << N) - 1, 0)


def label_candidate(present: bool, value: object, graph: GraphRecord) -> CandidateRecord:
    """Apply the schema gate and label the complete edge-conflict set."""
    if not present:
        return CandidateRecord(False, None, None, None, "missing")
    if not isinstance(value, str):
        return CandidateRecord(True, False, None, False, "nonstring")

    stripped = value.strip(_ASCII_WHITESPACE)
    claim = stripped.casefold().rstrip(".!").rstrip(_ASCII_WHITESPACE)
    if _INFEASIBILITY_CLAIM.fullmatch(claim):
        return CandidateRecord(True, False, None, False, "explicit_infeasibility_claim")
    tokens = [] if graph.nodes == 0 and not stripped else stripped.split("|", graph.nodes)
    if len(tokens) != graph.nodes:
        return CandidateRecord(True, False, None, False, "wrong_symbol_count")

    assigned = []
    upper = str(max(graph.colors - 1, 0))
    for token in tokens:
        token = token.strip(_ASCII_WHITESPACE)
        if not _INTEGER_TOKEN.fullmatch(token):
            return CandidateRecord(True, False, None, False, "noninteger_symbol")
        digits = token.lstrip("+-").lstrip("0") or "0"
        if (
            graph.colors == 0
            or (token.startswith("-") and digits != "0")
            or len(digits) > len(upper)
            or (len(digits) == len(upper) and digits > upper)
        ):
            return CandidateRecord(True, False, None, False, "color_outside_domain")
        assigned.append(int(digits))

    conflicts = 0
    for index, (u, v) in enumerate(graph.edges):
        if assigned[u] == assigned[v]:
            conflicts |= 1 << index
    exact_valid = conflicts == 0
    if exact_valid and not graph.oracle_feasible:
        raise RuntimeError(f"Exact witness contradicts feasibility audit for {graph.key!r}.")
    return CandidateRecord(True, True, conflicts, exact_valid, None)


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key in the staged archive or binding.")
        result[key] = value
    return result


def _read_binding(path: str | Path | None, input_hash: str):
    if path is None:
        return _ArchiveBinding(), None
    path = Path(path)
    binding_bytes = path.read_bytes()
    raw = json.loads(binding_bytes, object_pairs_hook=_unique_json_object)
    names = {"input_sha256", "task", "vertex_index_base", "parsed_container", "witness_vertex_order_field"}
    if not isinstance(raw, dict) or raw.keys() - names:
        raise ValueError("Archive binding must be a JSON object with recognized fields.")
    if raw.get("input_sha256") != input_hash:
        raise ValueError("Archive binding input_sha256 differs from the staged input.")
    task = None
    if "task" in raw:
        value = raw["task"]
        if not isinstance(value, str) or _tag(value) not in _TASK_ALIASES:
            raise ValueError("Archive binding task must name a recognized task.")
        task = _TASK_ALIASES[_tag(value)]
    for name in ("parsed_container", "witness_vertex_order_field"):
        if name in raw:
            value = raw[name]
            if not isinstance(value, str) or not value or value.strip() != value:
                raise ValueError(f"Archive binding {name} must name one exact JSON field.")
    base = _index_base(raw["vertex_index_base"]) if "vertex_index_base" in raw else None
    binding = _ArchiveBinding(task, base, raw.get("parsed_container"), raw.get("witness_vertex_order_field"))
    return binding, {
        "path": str(path.resolve()), "sha256": hashlib.sha256(binding_bytes).hexdigest(),
        "input_sha256": input_hash, "task": task, "vertex_index_base": base,
        "parsed_container": binding.parsed_container,
        "witness_vertex_order_field": binding.witness_vertex_order_field,
    }


def _declared_revision(decoded) -> str | None:
    if not isinstance(decoded, dict):
        return None
    layers = [decoded]
    layers.extend(
        decoded[name] for name in ("metadata", "provenance")
        if isinstance(decoded.get(name), dict)
    )
    declared = _field(layers, ("archive_revision", "revision"))
    if declared is _MISSING:
        return None
    if declared != ARCHIVE_REVISION:
        raise ValueError("The input declares a different revision from the frozen archive.")
    return declared


def _position_counts():
    return dict.fromkeys(
        ("positions", "present", "missing", "malformed", "exact_valid",
         "schema_valid_conflicting", "infeasibility_claims"), 0,
    )


def _count_candidate(counts, candidate):
    counts["positions"] += 1
    if not candidate.present:
        counts["missing"] += 1
        return
    counts["present"] += 1
    if not candidate.schema_ok:
        counts["malformed"] += 1
        counts["infeasibility_claims"] += int(
            candidate.audit_reason == "explicit_infeasibility_claim"
        )
    elif candidate.exact_valid:
        counts["exact_valid"] += 1
    else:
        counts["schema_valid_conflicting"] += 1


def _new_stratum_audit():
    return {
        "observed_graphs": 0, "oracle_checks": 0, "retained_graphs": 0,
        "retained_oracle_feasible_graphs": 0, "oracle_feasible_graphs": 0,
        "formal_math_graphs": 0,
        "source_vs_oracle": {
            label: {"feasible": 0, "infeasible": 0} for label in ("feasible", "infeasible")
        },
    }


def _new_model_audit():
    return {
        model: {
            "observed_graphs": 0, "oracle_checked_graphs": 0, "oracle_feasible_graphs": 0,
            "retained_graphs": 0, "retained_oracle_feasible_graphs": 0,
            "observed": _position_counts(), "retained": _position_counts(),
        }
        for model in MODEL_IDS
    }


def _inventory_checks(observed_count, by_stratum):
    return {
        "expected_total_count": observed_count == EXPECTED_GRAPH_COUNT,
        "required_strata_observed": all(by_stratum[stratum]["observed_graphs"] > 0 for stratum in STRATA),
        "required_strata_retained": all(by_stratum[stratum]["retained_graphs"] > 0 for stratum in STRATA),
    }


def require_frozen_inventory(audit):
    checks = _inventory_checks(audit["observed_graph_count"], audit["by_stratum"])
    if not all(checks.values()):
        failed = ", ".join(name for name, passed in checks.items() if not passed)
        raise InventoryError(
            f"Frozen archive inventory failed ({failed}). "
            f"Observed {audit['observed_graph_count']} unique graphs, expected {EXPECTED_GRAPH_COUNT}. "
            "Use --subset for an intentional fixture or subset replay."
        )


def load_archive(
    path: str | Path, check_deadline: DeadlineCheck, *, binding_path: str | Path | None = None,
) -> tuple[Cohort, dict, dict]:
    """Hash staged bytes and audit every graph before selecting the cohort."""
    check_deadline()
    input_path = Path(path)
    staged_bytes = input_path.read_bytes()
    input_hash = hashlib.sha256(staged_bytes).hexdigest()
    binding, binding_metadata = _read_binding(binding_path, input_hash)
    decoded = json.loads(staged_bytes, object_pairs_hook=_unique_json_object)
    del staged_bytes
    revision = _declared_revision(decoded)
    check_deadline()

    stratum_audit = {stratum: _new_stratum_audit() for stratum in STRATA}
    model_audit = {stratum: _new_model_audit() for stratum in STRATA}
    discrepancies, missing_positions, infeasibility_claims = [], [], []
    feasibility_cache = {}
    seen = set()
    retained = []

    for source in iter_archive_records(decoded, binding):
        check_deadline()
        key = source.key
        stratum = key[0]
        if key in seen:
            raise ValueError(f"Duplicate graph key {key!r}.")
        seen.add(key)
        vertex_map, edges = canonicalize_graph(source.vertices, source.edges)
        cache_key = (key, source.colors)
        oracle_feasible = is_k_colorable(len(vertex_map), source.colors, edges)
        feasibility_cache[cache_key] = oracle_feasible
        graph = GraphRecord(key, len(vertex_map), source.colors, edges, source.source_feasible, oracle_feasible)
        formal = source.task == "formal_math"
        retain = stratum in STRATUM_DIMENSIONS and formal and source.source_feasible

        if stratum not in stratum_audit:
            stratum_audit[stratum] = _new_stratum_audit()
            model_audit[stratum] = _new_model_audit()
        cell = stratum_audit[stratum]
        cell["observed_graphs"] += 1
        cell["oracle_checks"] += 1
        cell["formal_math_graphs"] += int(formal)
        cell["retained_graphs"] += int(retain)
        cell["retained_oracle_feasible_graphs"] += int(retain and oracle_feasible)
        cell["oracle_feasible_graphs"] += int(oracle_feasible)
        source_label = "feasible" if source.source_feasible else "infeasible"
        oracle_label = "feasible" if oracle_feasible else "infeasible"
        cell["source_vs_oracle"][source_label][oracle_label] += 1
        if source.source_feasible != oracle_feasible:
            discrepancies.append({
                "graph_key": key, "source_feasible": source.source_feasible,
                "oracle_feasible": oracle_feasible, "retained": retain,
            })

        candidate_rows = []
        for model, values in zip(MODEL_IDS, source.slots, strict=True):
            model_cell = model_audit[stratum][model]
            model_cell["observed_graphs"] += 1
            model_cell["oracle_checked_graphs"] += 1
            model_cell["oracle_feasible_graphs"] += int(oracle_feasible)
            model_cell["retained_graphs"] += int(retain)
            model_cell["retained_oracle_feasible_graphs"] += int(retain and oracle_feasible)
            row = []
            for repeat, value in zip(REPEAT_NAMES, values, strict=True):
                candidate = label_candidate(value is not _MISSING, value, graph)
                row.append(candidate)
                _count_candidate(model_cell["observed"], candidate)
                if retain:
                    _count_candidate(model_cell["retained"], candidate)
                location = {"graph_key": key, "model": model, "repeat": repeat, "retained": retain}
                if not candidate.present:
                    missing_positions.append(location)
                elif candidate.audit_reason == "explicit_infeasibility_claim":
                    infeasibility_claims.append({
                        **location, "source_feasible": graph.source_feasible,
                        "oracle_feasible": feasibility_cache[cache_key],
                        "claim_correct": not oracle_feasible,
                    })
            candidate_rows.append(tuple(row))
        if retain:
            retained.append((graph, tuple(candidate_rows)))

    stratum_rank = {stratum: index for index, stratum in enumerate(STRATA)}
    retained.sort(key=lambda item: (stratum_rank[item[0].key[0]], item[0].key[1]))
    cohort = Cohort(
        tuple(graph for graph, _ in retained), tuple(candidates for _, candidates in retained),
    )
    checks = _inventory_checks(len(seen), stratum_audit)
    audit = {
        "expected_graph_count": EXPECTED_GRAPH_COUNT,
        "observed_graph_count": len(seen),
        "retained_graph_count": len(retained),
        "inventory_matches_expected": all(checks.values()),
        "frozen_inventory_checks": checks,
        "expected_positions_per_graph_model": len(REPEAT_NAMES),
        "by_stratum": stratum_audit,
        "by_stratum_model": model_audit,
        "source_oracle_discrepancies": discrepancies,
        "missing_positions": missing_positions,
        "explicit_infeasibility_claims": infeasibility_claims,
    }
    provenance = {
        "input_path": str(input_path.resolve()), "input_sha256": input_hash,
        "archive_url": ARCHIVE_URL, "archive_revision": revision,
        "expected_archive_revision": ARCHIVE_REVISION,
        "archive_revision_status": "declared_by_input" if revision else "expected_only",
        "adapter_version": _ADAPTER_VERSION, "archive_binding": binding_metadata,
    }
    check_deadline()
    return cohort, audit, provenance


def prepare_sequences(
    cohort: Cohort, check_deadline: DeadlineCheck,
) -> tuple[tuple[tuple[OrderedSequence, ...], ...], ...]:
    """Construct immutable [graph, model, order] sequences and prefix caches."""
    graph_rows = []
    for graph, model_candidates in zip(cohort.graphs, cohort.candidates, strict=True):
        check_deadline()
        model_rows = []
        for model, archived in zip(MODEL_IDS, model_candidates, strict=True):
            if len(archived) != len(REPEAT_NAMES):
                raise ValueError(f"Wrong repeat-axis size for {graph.key!r}/{model}.")
            order_rows = []
            for order, permutation in ORDERS.items():
                candidates = tuple(archived[index] for index in permutation)
                support, coverage = [], []
                supported, covered = True, False
                for candidate in candidates:
                    supported = supported and candidate.present
                    covered = covered or candidate.exact_valid is True
                    support.append(supported)
                    coverage.append(covered if supported else None)

                group: H3Group = "unknown"
                if candidates[0].exact_valid:
                    group = "ineligible"
                elif support[-1]:
                    group = "newly_covered" if coverage[-1] else "persistent"

                conflicts = tuple(candidate.conflicts or 0 for candidate in candidates)
                unions = [0] * (1 << len(candidates))
                for subset in range(1, len(unions)):
                    lowest = subset & -subset
                    unions[subset] = unions[subset ^ lowest] | conflicts[lowest.bit_length() - 1]
                order_rows.append(OrderedSequence(
                    graph.key, model, order, len(graph.edges), candidates, tuple(support),
                    tuple(coverage), tuple(union.bit_count() for union in unions), group,
                ))
            model_rows.append(tuple(order_rows))
        graph_rows.append(tuple(model_rows))
    check_deadline()
    return tuple(graph_rows)