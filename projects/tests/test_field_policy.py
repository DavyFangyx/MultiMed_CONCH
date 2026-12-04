from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common.field_policy import (  # noqa: E402
    StrategySpec,
    apply_strategy,
    classify_field_path,
    classify_raw_values,
    enforce_field_policy,
    pool_decision,
    r_state_token,
    require_frozen_strategy,
    summarize_r_states,
    support_basis,
    validate_categories,
)


def _classification() -> dict[str, dict[str, str]]:
    def row(entity: str, field_name: str, category: str, subcategory: str = "") -> dict[str, str]:
        return {
            "entity": entity,
            "field": field_name,
            "category": category,
            "subcategory": subcategory,
            "definition": "",
            "note": "",
        }

    return {
        "case.primary_site": row("case", "primary_site", "D"),
        "case.submitter_id": row("case", "submitter_id", "M", "标识符"),
        "demographic.age_at_index": row("demographic", "age_at_index", "D"),
        "diagnosis.tumor_grade": row("diagnosis", "tumor_grade", "D"),
        "diagnosis.residual_disease": row("diagnosis", "residual_disease", "O"),
        "diagnosis.ajcc_pathologic_stage": row("diagnosis", "ajcc_pathologic_stage", "D"),
        "treatment.drug_category": row("treatment", "drug_category", "P"),
    }


def test_complete_r_state_distinguishes_placeholder_words() -> None:
    # The old three-state count would see one "placeholder" state here and
    # call the field constant.  The complete table sees two states.
    summary = summarize_r_states({"Unknown": 10, "Not Reported": 10})
    assert summary["n_states"] == 2
    assert summary["r_variable"] is True
    assert summary["support_n"] == 10

    decision = pool_decision(
        category="D",
        unique_count=0,
        r_state_frequency={"Unknown": 10, "Not Reported": 10},
    )
    assert decision["in_formal_dp_pool"] is True
    assert decision["in_research_pool"] is True
    assert decision["formal_admission_basis"] == "R"
    assert decision["r_state_count"] == 2
    assert decision["r_state_support_n"] == 10


def test_r_state_token_preserves_original_tokens() -> None:
    unknown = classify_raw_values(["Unknown"])
    not_reported = classify_raw_values(["Not Reported"])
    missing = classify_raw_values([None])
    observed = classify_raw_values(["Stage II"])

    assert r_state_token(unknown) == "Unknown"
    assert r_state_token(not_reported) == "Not Reported"
    assert r_state_token(missing) == "missing"
    assert r_state_token(observed) == "observed"
    assert r_state_token(unknown) != r_state_token(not_reported)

    mixed = classify_raw_values([["Stage II", "Unknown"]])
    assert mixed["state"] == "observed"
    assert mixed["mixed_real_placeholder"] is True
    assert r_state_token(mixed) == "observed"


def test_support_basis_uses_minimum_complete_state() -> None:
    basis, n = support_basis(
        observed=0, placeholder=20, missing=0, unique_count=0,
        r_state_frequency={"Unknown": 10, "Not Reported": 10},
    )
    assert (basis, n) == ("R", 10)

    # V support is still the observed count when V varies.
    basis, n = support_basis(
        observed=30, placeholder=20, missing=5, unique_count=3,
        r_state_frequency={"observed": 30, "Unknown": 10, "Not Reported": 10, "missing": 5},
    )
    assert (basis, n) == ("V", 30)


def test_pool_decision_roles_and_categories() -> None:
    alignment = pool_decision(category="M", role="alignment", observed=10, unique_count=10)
    assert alignment["current_use"] == ["alignment_only"]

    outcome = pool_decision(category="O", observed=10, unique_count=3)
    assert outcome["in_formal_dp_pool"] is False
    assert outcome["current_use"] == ["outcome_excluded"]

    management = pool_decision(category="M", observed=10, unique_count=3)
    assert management["in_formal_dp_pool"] is False
    assert management["in_research_pool"] is True

    r_only_post_v = pool_decision(
        category="D", temporal="post_landmark_only", unique_count=0,
        r_state_frequency={"Not Reported": 1, "missing": 455},
    )
    assert r_only_post_v["in_formal_dp_pool"] is True
    assert r_only_post_v["formal_admission_basis"] == "R"


def test_classification_is_single_mapping() -> None:
    paths = ["primary_site", "diagnoses[].tumor_grade", "diagnoses[].residual_disease"]
    resolved = classify_field_path("diagnoses[].tumor_grade", paths, _classification())
    assert resolved["category"] == "D"
    assert resolved["role"] == "field"

    identifier = classify_field_path("submitter_id", paths, _classification())
    assert identifier["role"] == "alignment"
    assert identifier["category"] == "M"

    outcome = classify_field_path("diagnoses[].residual_disease", paths, _classification())
    assert outcome["category"] == "O"


def test_usage_guard_rejects_o_and_undeclared_m() -> None:
    categories = enforce_field_policy(
        ["primary_site", "diagnoses[].ajcc_pathologic_stage"], mode="formal"
    )
    assert categories == {
        "primary_site": "D",
        "diagnoses[].ajcc_pathologic_stage": "D",
    }

    with pytest.raises(ValueError):
        enforce_field_policy(["diagnoses[].residual_disease"], mode="formal")
    with pytest.raises(ValueError):
        enforce_field_policy(
            ["diagnoses[].ajcc_staging_system_edition"], mode="research_diagnostic"
        )
    assert enforce_field_policy(
        ["diagnoses[].ajcc_staging_system_edition"],
        mode="research_diagnostic",
        allow_management=True,
    )["diagnoses[].ajcc_staging_system_edition"] == "M"


def test_usage_guard_rejects_alignment_audit_and_time_anchor_roles() -> None:
    # An identifier stays alignment-only even when M is otherwise declared.
    with pytest.raises(ValueError, match="alignment"):
        enforce_field_policy(
            ["submitter_id"], mode="research_diagnostic", allow_management=True
        )
    # System metadata stays audit-only.
    with pytest.raises(ValueError, match="audit"):
        enforce_field_policy(
            ["updated_datetime"], mode="research_diagnostic", allow_management=True
        )
    # Time anchors are only for landmark verification.
    with pytest.raises(ValueError, match="time_anchor"):
        enforce_field_policy(
            ["diagnoses[].days_to_diagnosis"],
            mode="research_diagnostic",
            allow_management=True,
        )
    # days_to_birth is an age value, not a time anchor.
    assert enforce_field_policy(
        ["demographic.days_to_birth"], mode="formal"
    )["demographic.days_to_birth"] == "D"


def test_validate_categories_matches_enforce() -> None:
    with pytest.raises(ValueError):
        validate_categories({"x": "O"}, mode="formal")
    with pytest.raises(ValueError):
        validate_categories({"x": "M"}, mode="formal")
    with pytest.raises(ValueError):
        validate_categories({"x": "M"}, mode="research_diagnostic")
    validate_categories({"x": "M"}, mode="research_diagnostic", allow_management=True)


def _row(field_path: str, category: str, *, in_formal: bool, in_research: bool,
         coverage: float = 1.0, unique_count: int = 3, mode_share: float = 0.2,
         r_variable: bool = False, alias_of: str = "") -> dict:
    return {
        "field_path": field_path,
        "category": category,
        "role": "field",
        "in_formal_dp_pool": in_formal,
        "in_research_pool": in_research,
        "coverage": coverage,
        "unique_count": unique_count,
        "mode_share": mode_share,
        "r_variable": r_variable,
        "alias_of": alias_of,
    }


def test_strategy_base_and_management_declaration() -> None:
    rows = [
        _row("a", "D", in_formal=True, in_research=True),
        _row("m", "M", in_formal=False, in_research=True),
        _row("o", "O", in_formal=False, in_research=False),
        _row("id", "M", in_formal=False, in_research=False),
    ]
    base = StrategySpec(strategy_id="B", base_pool="formal", status="pending")
    result = apply_strategy(base, rows)
    assert result["fields"] == ["a"]
    assert result["declared_management"] == []

    r1 = StrategySpec(strategy_id="R1", base_pool="formal", include_management=True)
    result = apply_strategy(r1, rows)
    assert result["fields"] == ["a", "m"]
    assert result["declared_management"] == ["m"]
    assert result["excluded"] == {}


def test_strategy_thresholds_and_alias() -> None:
    rows = [
        _row("low", "D", in_formal=True, in_research=True, coverage=0.2),
        _row("constant", "D", in_formal=True, in_research=True, unique_count=1),
        _row("rvar", "D", in_formal=True, in_research=True, unique_count=1, r_variable=True),
        _row("canon", "D", in_formal=True, in_research=True),
        _row("alias", "D", in_formal=True, in_research=True, alias_of="canon"),
    ]
    spec = StrategySpec(
        strategy_id="rules",
        base_pool="formal",
        rules=(
            {"rule": "R3_coverage", "threshold": 0.30},
            {"rule": "R4_degenerate", "min_unique": 2, "max_mode_share": 0.95, "keep_r_variation": True},
            {"rule": "R5_alias", "groups": [{"canonical": "canon", "aliases": ["alias"]}]},
        ),
    )
    result = apply_strategy(spec, rows)
    assert result["fields"] == ["rvar", "canon"]
    assert result["excluded"]["low"].startswith("R3_coverage")
    assert result["excluded"]["constant"].startswith("R4_degenerate")
    assert result["excluded"]["alias"] == "R5_alias:canon"
    assert result["strategy_fingerprint"]


def test_experiment_three_requires_frozen_strategy() -> None:
    pending = StrategySpec(strategy_id="pending", status="pending")
    with pytest.raises(ValueError):
        require_frozen_strategy(pending)
    frozen = StrategySpec(strategy_id="frozen", status="frozen")
    assert require_frozen_strategy(frozen) == frozen


def test_prediction_guard_rejects_misdeclared_snapshot_category() -> None:
    from field_graph.prediction import validate_field_use

    field = "diagnoses[].residual_disease"
    snapshot = {
        "fields": {field: {"category": "D"}},  # mis-declared as D
        "nodes": {field: {"R": {}, "V": {}}},
    }
    with pytest.raises(ValueError, match="disagrees with authoritative"):
        validate_field_use(snapshot, [field], mode="formal")

    # An undeclared category is resolved from the authority and still rejected.
    snapshot = {"fields": {field: {}}, "nodes": {field: {"R": {}, "V": {}}}}
    with pytest.raises(ValueError, match="non-D/P"):
        validate_field_use(snapshot, [field], mode="formal")


def test_strategy_stats_override_uses_training_values() -> None:
    rows = [_row("a", "D", in_formal=True, in_research=True, coverage=1.0)]
    spec = StrategySpec(
        strategy_id="train-side",
        rules=({"rule": "R3_coverage", "threshold": 0.30},),
    )
    assert apply_strategy(spec, rows)["fields"] == ["a"]
    result = apply_strategy(spec, rows, stats={"a": {"coverage": 0.1}})
    assert result["fields"] == []
    assert result["excluded"]["a"].startswith("R3_coverage")


def test_training_stats_must_be_complete() -> None:
    rows = [
        _row("a", "D", in_formal=True, in_research=True),
        _row("b", "D", in_formal=True, in_research=True),
    ]
    spec = StrategySpec(
        strategy_id="partial",
        rules=({"rule": "R3_coverage", "threshold": 0.30},),
    )
    with pytest.raises(ValueError, match="missing 1 candidate fields"):
        apply_strategy(spec, rows, stats={"a": {"coverage": 1.0}})

    r4 = StrategySpec(
        strategy_id="r4",
        rules=({"rule": "R4_degenerate", "min_unique": 2, "max_mode_share": 0.95},),
    )
    with pytest.raises(ValueError, match="mode_share"):
        apply_strategy(
            r4, rows, stats={"a": {"unique_count": 3}, "b": {"unique_count": 3}}
        )
    # Registry rows that lack mode_share may not be silently treated as 0.
    rows_without_mode = [dict(row) for row in rows]
    for row in rows_without_mode:
        row.pop("mode_share", None)
    with pytest.raises(ValueError, match="mode_share"):
        apply_strategy(r4, rows_without_mode)


def test_strategy_rejects_non_finite_and_out_of_range_values() -> None:
    r3 = StrategySpec(
        strategy_id="r3-bad",
        rules=({"rule": "R3_coverage", "threshold": 0.30},),
    )
    for bad in (float("nan"), float("inf"), float("-inf"), -0.01, 1.01):
        with pytest.raises(ValueError):
            apply_strategy(r3, [_row("a", "D", in_formal=True, in_research=True, coverage=bad)])

    r4 = StrategySpec(
        strategy_id="r4-bad",
        rules=({"rule": "R4_degenerate", "min_unique": 2, "max_mode_share": 0.95},),
    )
    for bad in (float("nan"), float("inf"), float("-inf"), -0.01, 1.01):
        with pytest.raises(ValueError):
            apply_strategy(
                r4, [_row("a", "D", in_formal=True, in_research=True, mode_share=bad)]
            )
    with pytest.raises(ValueError):
        apply_strategy(
            r4, [_row("a", "D", in_formal=True, in_research=True, unique_count=-1)]
        )

    # Thresholds are also finite and range-checked; NaN would otherwise make
    # every comparison False and silently keep the field.
    with pytest.raises(ValueError):
        apply_strategy(
            StrategySpec(strategy_id="r3-nan", rules=({"rule": "R3_coverage", "threshold": float("nan")},)),
            [_row("a", "D", in_formal=True, in_research=True)],
        )
    with pytest.raises(ValueError):
        apply_strategy(
            StrategySpec(strategy_id="r4-nan", rules=({"rule": "R4_degenerate", "max_mode_share": float("nan")},)),
            [_row("a", "D", in_formal=True, in_research=True)],
        )
    with pytest.raises(ValueError):
        apply_strategy(
            StrategySpec(strategy_id="r3-range", rules=({"rule": "R3_coverage", "threshold": 1.5},)),
            [_row("a", "D", in_formal=True, in_research=True)],
        )
    with pytest.raises(ValueError, match="boolean r_variable"):
        apply_strategy(
            StrategySpec(
                strategy_id="r4-bool",
                rules=({"rule": "R4_degenerate", "keep_r_variation": True},),
            ),
            [_row("a", "D", in_formal=True, in_research=True, r_variable="not-a-bool")],
        )


def test_r5_keeps_alias_when_canonical_was_filtered() -> None:
    rows = [
        _row("canon", "D", in_formal=True, in_research=True, coverage=0.1),
        _row("alias", "D", in_formal=True, in_research=True),
    ]
    spec = StrategySpec(
        strategy_id="r5-after-r3",
        rules=(
            {"rule": "R3_coverage", "threshold": 0.30},
            {"rule": "R5_alias", "groups": [{"canonical": "canon", "aliases": ["alias"]}]},
        ),
    )
    result = apply_strategy(spec, rows)
    assert result["fields"] == ["alias"]
    assert result["excluded"]["canon"].startswith("R3_coverage")
    assert "alias" not in result["excluded"]
    assert result["r5_skipped_groups"][0]["canonical"] == "canon"
    assert result["r5_skipped_groups"][0]["kept_aliases"] == ["alias"]
