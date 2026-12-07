"""Frozen settings for the offline graph-coloring replay experiment."""

from fractions import Fraction
from math import isclose
from pathlib import Path

INPUT_PATH = str(Path(__file__).resolve().parents[3] / "inputs" / "graph-coloring.json")
OUTPUT_PATH = "results.json"
SUBSET_OUTPUT_PATH = "subset-results.json"
ARCHIVE_REVISION = "4466b7cd29da6585b21f9c16b1ca2173b2d82292"
ARCHIVE_URL = f"https://github.com/AlexHeyman/LLMGraphColoring/tree/{ARCHIVE_REVISION}"
EXPECTED_GRAPH_COUNT = 2250

MODEL_IDS = ("gpt4o", "claude3.5s", "llama3.1_405B")
STRATA = ("7v3c", "8v4c")
STRATUM_DIMENSIONS = {"7v3c": (7, 3), "8v4c": (8, 4)}
REPEAT_NAMES = ("repeat0", "repeat1", "repeat2", "repeat3", "repeat4")
ARCHIVE_ORDER = "archive_order"
REVERSE_ARCHIVE_ORDER = "reverse_archive_order"
ORDERS = {
    ARCHIVE_ORDER: (0, 1, 2, 3, 4),
    REVERSE_ARCHIVE_ORDER: (4, 3, 2, 1, 0),
}
BUDGETS = (1, 2, 3, 4, 5)
HYPOTHESIS_BUDGETS = {"H1": (1, 4), "H2": (2, 4), "H3": (1, 5), "H4": (3,)}
THRESHOLDS = {
    "H1_amplification_pp": 1.0,
    "H1_attribution_margin_pp": 0.0,
    "H1_attribution_fraction": "1/5",
    "H2_reversal_sequence_gap": "1/50",
    "H2_reversal_rate_percent": 10.0,
    "H3_amplification_gap_pp": 2.0,
    "H4_joint_pass_correction_pp": 0.25,
}

RELEASE_POLICY_CLASSES = {
    "exact_all_edge_first_pass": "ExactAllEdgeFirstPass",
    "schema_only_first_pass": "SchemaOnlyFirstPass",
    "shared_all_but_one_edge_first_pass": "SharedAllButOneEdgeFirstPass",
    "refreshed_all_but_one_edge_first_pass": "RefreshedAllButOneEdgeFirstPass",
    "shared_floor_half_edge_first_pass": "SharedFloorHalfEdgeFirstPass",
    "refreshed_floor_half_edge_first_pass": "RefreshedFloorHalfEdgeFirstPass",
}
DIAGNOSTIC_CLASSES = {
    "repeat_conflict_first_pass_mass_exclusion": "RepeatConflictFirstPassMassExclusion",
    "three_way_shared_pass_term_exclusion": "ThreeWaySharedPassTermExclusion",
}
CONDITION_REGISTRY = {**RELEASE_POLICY_CLASSES, **DIAGNOSTIC_CLASSES}
RELEASE_POLICY_IDS = tuple(RELEASE_POLICY_CLASSES)
DIAGNOSTIC_IDS = tuple(DIAGNOSTIC_CLASSES)
SCORE_FIELDS = (
    "oracle_coverage",
    "valid_release",
    "invalid_release",
    "abstention",
    "expected_edge_checks",
)

SEEDS = tuple(range(20261201, 20261211))
PRIMARY_SEED = 20261201
PRIMARY_SEED_REPLICATES = 2000
AUXILIARY_SEED_REPLICATES = 128
BOOTSTRAP_BATCH_SIZE = 64
BOOTSTRAP_PERCENTILES = (2.5, 5, 95, 97.5)

WALL_TIME_LIMIT_SECONDS = 180
WORK_STOP_FRACTION = 0.8
RUNTIME_PLANNING_SECONDS = {
    "shared_work": 28,
    "amortized_per_condition_seed": 1.25,
    "condition_seed_work": 100,
    "total": 128,
    "margin": 52,
}

PRIMARY_METRIC_NAME = "primary_delta"
PRIMARY_BUDGETS = (1, 5)
PRIMARY_METRIC = {
    "model": "gpt4o",
    "order": ARCHIVE_ORDER,
    "policy": "shared_all_but_one_edge_first_pass",
    "contrast": (
        f"100 * mean_graph(invalid_release[K={PRIMARY_BUDGETS[1]}] - "
        f"invalid_release[K={PRIMARY_BUDGETS[0]}])"
    ),
    "direction": "minimize",
    "unit": "percentage_points",
}

_CONDITION_CELL = f"all/{PRIMARY_METRIC['model']}/{PRIMARY_METRIC['order']}"
_POOLED_CELL = f"all/pooled/{ARCHIVE_ORDER}"
_TERMINAL = BUDGETS[-1]
_REPEAT, _TRIPLE = DIAGNOSTIC_IDS

CONDITION_HEADLINES = {
    policy: (
        f"invalid_release_k{_TERMINAL}",
        f"policy/{policy}/K{_TERMINAL}/invalid_release/{_CONDITION_CELL}",
    )
    for policy in RELEASE_POLICY_IDS
}
CONDITION_HEADLINES.update({
    _REPEAT: ("contribution_pp", f"H1/all_but_one/contribution/{_POOLED_CELL}"),
    _TRIPLE: ("joint_pass_correction_pp", f"H4/floor_half/joint_pass_correction/{_POOLED_CELL}"),
})

CONDITION_REQUIRED_ESTIMANDS = {
    policy: tuple(
        f"policy/{policy}/K{_TERMINAL}/{field}/{_CONDITION_CELL}"
        for field in SCORE_FIELDS
    )
    for policy in RELEASE_POLICY_IDS
}
CONDITION_REQUIRED_ESTIMANDS[PRIMARY_METRIC["policy"]] += (PRIMARY_METRIC_NAME,)
CONDITION_REQUIRED_ESTIMANDS.update({
    _REPEAT: tuple(
        f"H1/{coverage}/contribution/{_POOLED_CELL}"
        for coverage in ("all_but_one", "floor_half")
    ),
    _TRIPLE: tuple(
        f"H4/{coverage}/joint_pass_correction/{_POOLED_CELL}"
        for coverage in ("all_but_one", "floor_half")
    ),
})


def validate_protocol() -> None:
    """Raise ValueError if configured replay axes or schedules disagree."""
    if len(MODEL_IDS) != 3 or len(set(MODEL_IDS)) != 3:
        raise ValueError("The model axis must contain three distinct archive IDs.")
    if len(STRATA) != 2 or tuple(STRATUM_DIMENSIONS) != STRATA:
        raise ValueError("Stratum dimensions must follow the two-stratum axis order.")
    for stratum, (nodes, colors) in STRATUM_DIMENSIONS.items():
        if not 1 <= colors <= nodes or stratum != f"{nodes}v{colors}c":
            raise ValueError(f"Invalid graph dimensions for stratum {stratum!r}.")

    slots = tuple(range(5))
    if REPEAT_NAMES != tuple(f"repeat{slot}" for slot in slots):
        raise ValueError("The archive axis must contain repeat0 through repeat4.")
    if tuple(ORDERS) != (ARCHIVE_ORDER, REVERSE_ARCHIVE_ORDER):
        raise ValueError("The order axis must list archive order, then reverse order.")
    if ORDERS[ARCHIVE_ORDER] != slots or ORDERS[REVERSE_ARCHIVE_ORDER] != slots[::-1]:
        raise ValueError("Orders must traverse the same five slots in opposite directions.")
    if BUDGETS != tuple(slot + 1 for slot in slots):
        raise ValueError("Budgets must match the five consecutive prefix lengths.")
    if HYPOTHESIS_BUDGETS != {"H1": (1, 4), "H2": (2, 4), "H3": (1, 5), "H4": (3,)}:
        raise ValueError("Hypothesis budgets must match the frozen protocol.")

    if (
        len(RELEASE_POLICY_IDS) != 6
        or len(DIAGNOSTIC_IDS) != 2
        or tuple(RELEASE_POLICY_CLASSES) != RELEASE_POLICY_IDS
        or tuple(DIAGNOSTIC_CLASSES) != DIAGNOSTIC_IDS
        or tuple(CONDITION_REGISTRY) != RELEASE_POLICY_IDS + DIAGNOSTIC_IDS
        or CONDITION_REGISTRY != {**RELEASE_POLICY_CLASSES, **DIAGNOSTIC_CLASSES}
        or len(set(CONDITION_REGISTRY.values())) != 8
    ):
        raise ValueError("Expected six release policies and two distinct mechanism diagnostics.")
    if len(SCORE_FIELDS) != 5 or len(set(SCORE_FIELDS)) != 5:
        raise ValueError("The score axis must contain five distinct fields.")
    if (
        PRIMARY_METRIC["model"] not in MODEL_IDS
        or PRIMARY_METRIC["order"] not in ORDERS
        or PRIMARY_METRIC["policy"] not in RELEASE_POLICY_IDS
        or PRIMARY_BUDGETS != (BUDGETS[0], BUDGETS[-1])
    ):
        raise ValueError("The primary metric must use a valid cell and the endpoint budgets.")
    if set(CONDITION_HEADLINES) != set(CONDITION_REGISTRY) or (
        set(CONDITION_REQUIRED_ESTIMANDS) != set(CONDITION_REGISTRY)
    ):
        raise ValueError("Every condition needs a headline and a required endpoint list.")
    for condition, endpoints in CONDITION_REQUIRED_ESTIMANDS.items():
        if CONDITION_HEADLINES[condition][1] not in endpoints or len(set(endpoints)) != len(endpoints):
            raise ValueError(f"Invalid required endpoints for {condition!r}.")
    for key in ("H1_attribution_fraction", "H2_reversal_sequence_gap"):
        if not 0 < Fraction(THRESHOLDS[key]) <= 1:
            raise ValueError(f"{key} must be an exact fraction in (0, 1].")

    if len(SEEDS) != 10 or len(set(SEEDS)) != 10 or SEEDS[0] != PRIMARY_SEED:
        raise ValueError("The bootstrap schedule requires ten distinct seeds, primary first.")
    if not 0 < BOOTSTRAP_BATCH_SIZE <= AUXILIARY_SEED_REPLICATES < PRIMARY_SEED_REPLICATES:
        raise ValueError("Invalid bootstrap batch size or replicate counts.")
    if BOOTSTRAP_PERCENTILES != (2.5, 5, 95, 97.5):
        raise ValueError("Bootstrap percentiles must match the prespecified inference bounds.")

    plan = RUNTIME_PLANNING_SECONDS
    planned_work = len(CONDITION_REGISTRY) * len(SEEDS) * plan["amortized_per_condition_seed"]
    if (
        not 0 < WORK_STOP_FRACTION < 1
        or not isclose(plan["condition_seed_work"], planned_work)
        or plan["total"] != plan["shared_work"] + plan["condition_seed_work"]
        or plan["total"] + plan["margin"] != WALL_TIME_LIMIT_SECONDS
        or plan["total"] >= WALL_TIME_LIMIT_SECONDS * WORK_STOP_FRACTION
    ):
        raise ValueError("The runtime plan must fit before the configured work cutoff.")