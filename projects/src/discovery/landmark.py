"""Patient-level landmark mask for Field Bank extraction.

Timed families reuse time_stats slot numbering. The only clock used for
extraction is t_record: keep a slot iff status is not unlocated/non_informative
and finite t_hi <= T. T is an external landmark start time in days, not the
survival endpoint. t_write / updated_datetime is never checked.

Untimed entities (case / demographic / exposures / family_histories) are
not masked. Missing T or missing t_record drops that timed slot.
The Field Bank schema stays shared: dropped values become the existing
missing placeholder, they do not remove columns.
"""

from __future__ import annotations

import argparse

from common.fields import extract_path_values
from common.paths import (
    landmark_tag as build_landmark_tag,
    parse_landmark_time_value,
    resolve_landmark_time_tokens,
)
from time_stats import DELTA_RESP, FAMILY_PATHS, extract_patient_time_record


_FAMILY_PREFIXES = tuple(
    sorted(FAMILY_PATHS.items(), key=lambda item: len(item[1]), reverse=True)
)

def timed_family_for_field(field_path: str) -> tuple[str | None, str]:
    raw = str(field_path or "")
    for family, prefix in _FAMILY_PREFIXES:
        if raw == prefix:
            return family, ""
        if raw.startswith(prefix + "."):
            return family, raw[len(prefix):].lstrip(".")
    return None, raw


def coerce_landmark_time(landmark_time):
    parsed = parse_landmark_time_value(landmark_time)
    if parsed is None:
        raise ValueError("开启 landmark 时必须传入 --landmark_time 天数，不能是 none")
    return float(parsed)


def parse_landmark_options(args) -> tuple[bool, float | None]:
    parsed = parse_landmark_time_value(getattr(args, "landmark_time", None))
    if parsed is None:
        return False, None
    return True, float(parsed)


def add_landmark_cli_args(parser, *, extraction: bool = True) -> None:
    parser.add_argument(
        "--landmark_time",
        required=True,
        help=(
            "全局 landmark 起点：天数、none、逗号列表或 all。none 关闭 Field Bank 取值时的患者级 landmark mask"
            if extraction
            else "全局 landmark 起点：天数、none、逗号列表或 all。筛选产物按 landmark_{T} / no_mask(landmark off)分目录；none 时 R0 整层删除路径含 diagnoses / follow_ups 的字段"
        ),
    )


def with_landmark_time(args, landmark_time):
    bound = argparse.Namespace(**vars(args))
    bound.landmark_time = landmark_time
    bound.landmark_tag = landmark_dir_tag(bound)
    return bound


def iter_landmark_args(args, *, scan_roots=None, context: str | None = None):
    tokens = resolve_landmark_time_tokens(
        getattr(args, "landmark_time", None),
        scan_roots=scan_roots,
        context=context,
    )
    for token in tokens:
        yield with_landmark_time(args, token)


def landmark_dir_tag(args) -> str:
    use_landmark, landmark_time = parse_landmark_options(args)
    return build_landmark_tag(
        no_landmark=not use_landmark,
        landmark_time=landmark_time,
    )


def landmark_policy(use_landmark: bool) -> str:
    return "t_hi_le_landmark_time" if use_landmark else "off"


def patient_landmark(
    case: dict,
    landmark_time,
    dataset_name: str | None = None,
    *,
    legacy_prior_rule: bool = False,
) -> dict:
    record = extract_patient_time_record(
        case, dataset_name=dataset_name, legacy_prior_rule=legacy_prior_rule,
    )
    return {
        "last_time": coerce_landmark_time(landmark_time),
        "slots": record.get("_slots") or {},
        "record": record,
    }


def resolve_landmark(
    case: dict,
    landmark=True,
    dataset_name: str | None = None,
    landmark_time=None,
    *,
    legacy_prior_rule: bool = False,
):
    if landmark is False or landmark is None:
        return None
    if landmark is True:
        return patient_landmark(
            case, landmark_time, dataset_name=dataset_name,
            legacy_prior_rule=legacy_prior_rule,
        )
    return landmark


def slot_passes_landmark(slot: dict, landmark: dict) -> bool:
    last_time = landmark.get("last_time")
    if last_time is None:
        return False
    status = slot.get("record_status")
    if status in {"unlocated", "non_informative"}:
        return False
    days = slot.get("record_hi")
    if days is None:
        days = slot.get("record_days")
    if days is None or days == float("inf"):
        return False
    return days <= last_time


def passing_family_objects(field_path: str, landmark: dict) -> tuple[str | None, str, list]:
    family, remainder = timed_family_for_field(field_path)
    if family is None:
        return None, remainder, []
    objs = []
    for slot in landmark.get("slots", {}).get(family) or []:
        if slot_passes_landmark(slot, landmark) and isinstance(slot.get("obj"), dict):
            objs.append(slot["obj"])
    return family, remainder, objs


def extract_from_objects(objects: list, remainder: str) -> list:
    if not remainder:
        return list(objects)
    values = []
    for obj in objects:
        if isinstance(obj, dict):
            values.extend(extract_path_values(obj, remainder))
    return values

def legacy_primary_raw_values(case: dict, field_path: str, values: list,
                              family: str | None, remainder: str) -> list:
    """Pre-nearest-rule extraction for landmark=False / no_mask.

    Kept exactly for the legacy/off/manual branches: a direct diagnosis field
    uses ``get_primary_diagnosis`` (earliest raw day) when that record has the
    leaf, otherwise the already-extracted values. The landmark-qualified path
    uses :func:`select_nearest_record` instead.
    """
    use_primary = family == "diagnoses" or (
        family is None and field_path.startswith("diagnoses[]")
    )
    if not use_primary:
        return values
    from common.fields import get_primary_diagnosis

    diagnoses = case.get("diagnoses", [])
    diag_remainder = remainder if family == "diagnoses" else field_path[len("diagnoses[]"):].lstrip(".")
    leaf = field_path.split(".")[-1].replace("[]", "")
    if "." not in diag_remainder:
        primary = get_primary_diagnosis(diagnoses if isinstance(diagnoses, list) else [])
        if primary and leaf in primary:
            return [primary.get(leaf)]
    return values




class LandmarkSelectionConflict(ValueError):
    """Same-day candidates disagree after the research-primary tie-break."""


def select_nearest_record(field_path: str, family: str | None, remainder: str,
                          objects: list, last_time: float | None = None,
                          case: dict | None = None) -> dict:
    """Select the qualifying record nearest to the landmark for one field.

    Family clocks follow the existing landmark protocol:

    * diagnoses: raw ``days_to_diagnosis`` (never the normalised record_hi);
    * treatments: end date/outcome (``days_to_treatment_end`` + Δ_resp);
      a start-only record has no evidence that the treatment record was
      complete, so it is not used as a start-time proxy;
    * pathology_details: parent diagnosis ``days_to_diagnosis`` (the object
      itself has no usable day);
    * follow_ups: ``days_to_follow_up``.

    Same-day ties follow the user's 2026-12-08 rulings in
    :func:`_same_day_resolution`: C-defined join fields keep their meaningful
    values; other diagnoses prefer real values and a real classification, then
    fall back to the earlier record; treatments are grouped by the legacy
    atomic-extraction key and merged (M1) or kept earliest; pathology/follow-up
    keep the earliest record.  Families without a protocol clock are returned as
    ``unsupported`` so callers can keep their current path.

    The pathology and treatment branches here are LEGACY: they remain for old
    atomic snapshot extraction/reproduction.  The current mainline builds
    per-detail pathology object rows and treatment_event objects separately and
    does not call this selector for those families.
    """
    import json

    if family not in {"diagnoses", "diagnoses_treatments",
                      "diagnoses_pathology_details", "follow_ups"}:
        return {"status": "unsupported", "family": family, "values": [],
                "selected": None, "candidates": []}

    parent_by_tx = {}
    parent_by_path = {}
    if case:
        for diagnosis in (case.get("diagnoses") or []):
            if not isinstance(diagnosis, dict):
                continue
            for treatment in (diagnosis.get("treatments") or []):
                if isinstance(treatment, dict):
                    parent_by_tx[id(treatment)] = diagnosis
            for pathology in (diagnosis.get("pathology_details") or []):
                if isinstance(pathology, dict):
                    parent_by_path[id(pathology)] = diagnosis

    def _day(obj: dict) -> float | None:
        if family == "diagnoses":
            raw = obj.get("days_to_diagnosis")
            try:
                return float(raw)
            except (TypeError, ValueError):
                if _norm_cat_local(obj.get("classification_of_tumor")) == "prior primary":
                    return 0.0
                return None
        if family == "diagnoses_treatments":
            end = obj.get("days_to_treatment_end")
            try:
                day = float(end)
                if str(obj.get("treatment_outcome") or "").strip():
                    return day + DELTA_RESP
                return day
            except (TypeError, ValueError):
                pass
            # Start-only records are not evidence of t_record completion; the
            # landmark gate remains t_hi<=T. The start is used only to order
            # records that already passed that gate for the same-day M1 /
            # multi-modality resolution ruled by the user.
            start = obj.get("days_to_treatment_start")
            try:
                return float(start)
            except (TypeError, ValueError):
                pass
            parent = parent_by_tx.get(id(obj)) or {}
            if _norm_cat_local(parent.get("classification_of_tumor")) == "prior primary":
                return 0.0
            if _norm_cat_local(obj.get("timepoint_category")) == "prior to diagnosis":
                if _norm_cat_local(parent.get("prior_treatment")) == "yes":
                    return 0.0
            return None
        if family == "diagnoses_pathology_details":
            parent = parent_by_path.get(id(obj)) or {}
            raw = parent.get("days_to_diagnosis")
            try:
                return float(raw)
            except (TypeError, ValueError):
                if _norm_cat_local(parent.get("classification_of_tumor")) == "prior primary":
                    return 0.0
                return None
        if family == "follow_ups":
            raw = obj.get("days_to_follow_up")
            try:
                return float(raw)
            except (TypeError, ValueError):
                return None
        return None

    candidates = []
    skipped_future: list[str] = []
    skipped_no_day: list[str] = []
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        values = extract_from_objects([obj], remainder)
        if not values:
            continue
        day = _day(obj)
        if day is None:
            skipped_no_day.append(str(obj.get("submitter_id") or obj.get("treatment_id") or obj.get("pathology_detail_id") or ""))
            continue
        if last_time is not None and day > float(last_time):
            skipped_future.append(str(obj.get("submitter_id") or obj.get("treatment_id") or obj.get("pathology_detail_id") or ""))
            continue
        candidates.append({"day": day, "obj": obj, "values": values})
    if not candidates:
        return {"status": "missing", "family": family, "values": [],
                "selected": None, "candidates": [],
                "skipped_future": skipped_future, "skipped_no_day": skipped_no_day}
    max_day = max(candidate["day"] for candidate in candidates)
    top = [candidate for candidate in candidates if candidate["day"] == max_day]
    if len(top) > 1:
        if family == "diagnoses":
            primary = [
                candidate for candidate in top
                if str(candidate["obj"].get("diagnosis_is_primary_disease", "")).strip().lower() == "true"
            ]
            if primary:
                top = primary
        resolution = _same_day_resolution(
            field_path, family, top, parent_by_tx, parent_by_path,
        )
    else:
        resolution = {"objects": [top[0]["obj"]], "values": list(top[0]["values"]),
                      "rule": "single"}
    return {
        "status": "selected",
        "family": family,
        "day": max_day,
        "values": list(resolution["values"]),
        "selected": resolution["objects"][0],
        "selected_objects": resolution["objects"],
        "resolution_rule": resolution["rule"],
        "candidates": candidates,
        "skipped_future": skipped_future,
        "skipped_no_day": skipped_no_day,
    }


def _norm_cat_local(value) -> str:
    return str(value or "").strip().lower()


def _record_order(obj: dict) -> int:
    import re
    for key in ("submitter_id", "treatment_id", "pathology_detail_id",
                "diagnosis_id", "follow_up_id"):
        text = str(obj.get(key) or "")
        match = re.search(r"(\d+)$", text)
        if match:
            return int(match.group(1))
        if text:
            return 1
    return 1


def _is_real_value(value) -> bool:
    from common.missingness import classify_raw_value
    return classify_raw_value(value) == "valid"


def _values_real(values) -> bool:
    return any(_is_real_value(value) for value in values)


def _same_day_resolution(field_path: str, family: str, top: list,
                         parent_by_tx: dict, parent_by_path: dict) -> dict:
    """Resolve same-day candidates under the user's 2026-12-08 rulings."""
    import json

    if family == "diagnoses":
        from field_graph.field_encoding_config import SAME_DAY_JOIN_FIELDS

        if field_path in SAME_DAY_JOIN_FIELDS:
            real = [candidate for candidate in top if _values_real(candidate["values"])]
            pool = real or top
            values = []
            for candidate in pool:
                values.extend(candidate["values"])
            return {"objects": [candidate["obj"] for candidate in pool],
                    "values": values, "rule": "same_day_join_meaningful"}
        real = [candidate for candidate in top if _values_real(candidate["values"])]
        pool = real or top
        if len(pool) > 1:
            class_real = [
                candidate for candidate in pool
                if _is_real_value(candidate["obj"].get("classification_of_tumor"))
            ]
            if class_real:
                pool = class_real
        if len(pool) > 1:
            keys = {json.dumps(candidate["values"], sort_keys=True, default=str)
                    for candidate in pool}
            if len(keys) > 1:
                # No real-value/class preference can separate them: the user
                # ruled to keep the earliest record (no suffix = 1).
                chosen = min(pool, key=lambda candidate: _record_order(candidate["obj"]))
                return {"objects": [chosen["obj"]], "values": list(chosen["values"]),
                        "rule": "earliest_record_fallback"}
        chosen = pool[0]
        return {"objects": [chosen["obj"]], "values": list(chosen["values"]),
                "rule": "real_over_not_reported" if len(top) > 1 else "single"}
    if family == "diagnoses_treatments":
        # LEGACY atomic-treatment scalar extraction only.  Current treatment
        # events use parent diagnosis x treatment_type x start day in
        # field_graph.treatment_group and never merge different events here.
        from field_graph.field_encoding_config import TREATMENT_OBJECT_KEY_ATTRS

        groups = {}
        for candidate in top:
            obj = candidate["obj"]
            parent = parent_by_tx.get(id(obj)) or {}
            key = (id(parent),) + tuple(obj.get(attr) for attr in TREATMENT_OBJECT_KEY_ATTRS)
            groups.setdefault(key, []).append(candidate)
        chosen = min(groups.values(),
                     key=lambda group: min(_record_order(item["obj"]) for item in group))
        values = []
        for candidate in chosen:
            values.extend(candidate["values"])
        return {"objects": [candidate["obj"] for candidate in chosen],
                "values": values,
                "rule": "m1_merge" if len(chosen) > 1 else "earliest_same_day"}
    if family == "diagnoses_pathology_details":
        # LEGACY earliest-detail fallback for old atomic pathology extraction.
        # The current mainline keeps every D-qualified detail as its own object
        # row (pathology_group.py) and does not call this selector.
        chosen = min(top, key=lambda candidate: _record_order(candidate["obj"]))
        return {"objects": [chosen["obj"]], "values": list(chosen["values"]),
                "rule": "earliest_detail"}
    if family == "follow_ups":
        chosen = min(top, key=lambda candidate: _record_order(candidate["obj"]))
        return {"objects": [chosen["obj"]], "values": list(chosen["values"]),
                "rule": "earliest_follow_up"}
    return {"objects": [top[0]["obj"]], "values": list(top[0]["values"]),
            "rule": "single"}
