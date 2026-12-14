"""Liu2018 Table 3 OS/PFI endpoint audit.

Spec: z_notes/protocol0_cohort_selection/OS_PFI实现与Liu2018表3核对说明.md
Reads local Biotab txt files and raw GDC clinical JSON only; recomputes OS and
PFI per patient per source, compares aggregate counts with the paper's Table 3,
and writes four audit artifacts to the isolated out_root:

  patients.csv / table3_comparison.csv / discrepancies.csv / run_config.json

Determinism: same inputs rerun must produce identical CSV content and ordering.
All ordering is via sorted keys; evidence snippets preserve (file, line) order.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from collections import OrderedDict
from pathlib import Path

import pandas as pd

from common.datasets import load_dataset_configs, resolve_dataset_names
from common.paths import PROJECT_ROOT

RULES_VERSION = "2026-11-25.1"

ENDPOINT_OS = "OS"
ENDPOINT_PFI = "PFI"
SOURCE_BIOTAB = "biotab"
SOURCE_JSON = "json"
ENDPOINTS = (ENDPOINT_OS, ENDPOINT_PFI)
SOURCES = (SOURCE_BIOTAB, SOURCE_JSON)

BIOTAB_ROOT = PROJECT_ROOT / "ClinicDatasets" / "gdc_clinical" / "biotab"
DEFAULT_AUDIT_OUT = PROJECT_ROOT / "results" / "liu2018_endpoint_audit"

# ---- Table 3 fixed values copied from the paper (spec section 6) ----
# key = cancer short name; value = (N, OS Event, OS Censored, PFI Event, PFI Censored)
PAPER_TABLE3 = OrderedDict(
    [
        ("ACC", (92, 34, 58, 49, 43)),
        ("BLCA", (412, 181, 231, 177, 235)),
        ("BRCA", (1097, 151, 946, 145, 952)),
        ("CESC", (307, 71, 236, 71, 236)),
        ("CHOL", (45, 22, 23, 23, 22)),
        ("COAD", (459, 102, 357, 123, 336)),
        ("DLBC", (48, 9, 39, 12, 36)),
        ("ESCA", (185, 77, 108, 87, 98)),
        ("GBM", (596, 491, 105, 506, 90)),
        ("HNSC", (528, 223, 305, 198, 330)),
        ("KICH", (113, 13, 100, 17, 96)),
        ("KIRC", (537, 177, 360, 162, 375)),
        ("KIRP", (291, 44, 247, 58, 233)),
        ("LAML", (200, 133, 67, None, None)),
        ("LGG", (515, 125, 390, 192, 323)),
        ("LIHC", (377, 132, 245, 185, 192)),
        ("LUAD", (522, 188, 334, 213, 309)),
        ("LUSC", (504, 219, 285, 149, 355)),
        ("MESO", (87, 74, 13, 61, 26)),
        ("OV", (587, 349, 236, 414, 173)),
        ("PAAD", (185, 100, 85, 110, 75)),
        ("PCPG", (179, 6, 173, 21, 158)),
        ("PRAD", (500, 10, 490, 93, 407)),
        ("READ", (170, 26, 144, 39, 131)),
        ("SARC", (261, 99, 162, 139, 122)),
        ("SKCM", (470, 216, 247, 309, 154)),
        ("STAD", (443, 172, 271, 143, 300)),
        ("TGCT", (134, 4, 130, 35, 99)),
        ("THCA", (507, 16, 491, 52, 455)),
        ("THYM", (124, 9, 115, 22, 102)),
        ("UCEC", (548, 91, 457, 124, 424)),
        ("UCS", (57, 35, 22, 37, 20)),
        ("UVM", (80, 23, 57, 30, 50)),
    ]
)

# ---- field resolution per biotab table (first candidate present wins) ----
# The legacy alias days_to_new_tumor_event_after_initial_treatment was confirmed
# as synonym of new_tumor_event_dx_days_to via the description row of files that
# carry the new header (e.g. BRCA nte: header=new_tumor_event_dx_days_to,
# desc=days_to_new_tumor_event_after_initial_treatment).
FIELD_CANDIDATES = OrderedDict(
    [
        ("uuid", ["bcr_patient_uuid"]),
        ("patient_id", ["bcr_patient_barcode"]),
        ("followup_id", ["bcr_followup_barcode"]),
        ("vital", ["vital_status"]),
        ("death_time", ["death_days_to", "days_to_death"]),
        ("contact_time", ["last_contact_days_to", "days_to_last_followup"]),
        ("tumor", ["tumor_status"]),
        ("nte_ind", ["new_tumor_event_dx_indicator"]),
        ("nte_type", ["new_tumor_event_type", "new_neoplasm_event_type"]),
        ("nte_time", ["new_tumor_event_dx_days_to", "days_to_new_tumor_event_after_initial_treatment"]),
        ("nte_prior_bcr", ["new_tumor_event_prior_to_bcr_tumor"]),
    ]
)

IDENTITY_COLUMNS = ("bcr_patient_uuid", "bcr_patient_barcode", "bcr_followup_barcode", "bcr_followup_uuid")

MISSING_CODES = frozenset(
    {
        "[Not Available]",
        "[Not Applicable]",
        "[Unknown]",
        "[Discrepancy]",
        "[Completed]",
        "[Pending]",
        "[Not Evaluated]",
        "null",
    }
)

# new_tumor_event_type / new_neoplasm_event_type tokens observed across all 33
# local biotab directories (split on "|" first). Unmapped tokens are reported,
# never guessed (spec 5.1).
EVENT_TYPE_TOKENS = frozenset(
    {
        "Biochemical evidence of disease",
        "Distant Metastasis",
        "Metastatic",
        "Locoregional (Urothelial tumor event)",
        "Locoregional Disease",
        "Locoregional Recurrence",
        "Regional lymph node",
        "Intrahepatic Recurrence",
        "Extrahepatic Recurrence",
        "Intrapleural Progression",
        "New Primary Tumor",
        "New primary melanoma",
        "Progression of Disease",
        "Recurrence",
        "Both Locoregional and Distant Metastasis",
    }
)
NON_EVENT_TYPE_TOKENS = frozenset({"No New Tumor Event"})
KNOWN_TYPE_TOKENS = EVENT_TYPE_TOKENS | NON_EVENT_TYPE_TOKENS | frozenset(
    {"[Not Available]", "[Not Applicable]", "[Unknown]", "[Discrepancy]", ""}
)

# ---- small helpers ----

def dataset_short(name: str) -> str:
    return name.replace("TCGA_", "").replace("TCGA-", "")


def biotab_dir_for(name: str) -> Path:
    return BIOTAB_ROOT / f"TCGA-{dataset_short(name)}"


def _norm(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def parse_days_value(raw, *, issues: list, where: str = "") -> float | None:
    """Parse a day count, preserving zero/negative values; missing codes -> None.

    Numeric parse failures are ALWAYS appended to `issues` (spec: 解析失败必须
    报告,禁止无记录地吞掉异常). Every endpoint computation passes its own
    list so failures land in discrepancies.csv as category parse_failure.
    """
    text = _norm(raw)
    if text == "":
        return None
    if text in MISSING_CODES:
        return None
    try:
        return float(text)
    except ValueError:
        issues.append({"category": "parse_failure", "detail": f"{where}: {text!r}"})
        return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---- biotab txt reading ----

def classify_biotab_file(name: str) -> str | None:
    """Map a biotab file basename to a category; None = ignored (drug/radiation/omf...)."""
    if "clinical_patient_" in name:
        return "patient"
    if "clinical_follow_up_" in name and "_nte_" in name:
        return "follow_up_nte"
    if "clinical_follow_up_" in name:
        return "follow_up"
    if "clinical_nte_" in name:
        return "nte"
    return None


def read_biotab_file(path: Path):
    """Read a BCR biotab txt (3 header rows, data from row 4).

    Returns (header, desc, records, issues). Malformed rows (field count
    mismatch) are reported via issues and never silently zipped/truncated.
    """
    header: list[str] = []
    desc: list[str] = []
    records: list[dict] = []
    issues: list[dict] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    if not lines:
        return header, desc, records, issues
    header = lines[0].rstrip("\n").split("\t")
    desc = lines[1].rstrip("\n").split("\t") if len(lines) > 1 else []
    for line_no, line in enumerate(lines[3:], start=4):
        parts = line.rstrip("\n").split("\t")
        if len(parts) != len(header):
            issues.append(
                {
                    "category": "malformed_row",
                    "file": str(path),
                    "line": line_no,
                    "n_fields": len(parts),
                    "n_header": len(header),
                }
            )
            continue
        record = OrderedDict(zip(header, parts))
        record["_file"] = str(path)
        record["_line"] = line_no
        records.append(record)
    return header, desc, records, issues


def resolve_table_columns(header: list[str]) -> dict:
    """Normalized field name -> actual column name (None if absent in table)."""
    resolved = {}
    present = set(header)
    for norm, candidates in FIELD_CANDIDATES.items():
        resolved[norm] = next((c for c in candidates if c in present), None)
    return resolved


def table_non_identity_fields(record: dict, cols: dict) -> dict:
    """All non-empty fields except identity columns (for shell detection)."""
    out = {}
    for key, value in record.items():
        if key.startswith("_"):
            continue
        if key in IDENTITY_COLUMNS:
            continue
        if _norm(value):
            out[key] = value
    return out


# ---- biotab per-dataset patient assembly ----

class BiotabPatient:
    __slots__ = ("patient_id", "patient_rows", "follow_up_rows", "nte_rows", "follow_up_nte_rows")

    def __init__(self, patient_id: str):
        self.patient_id = patient_id
        self.patient_rows: list[dict] = []
        self.follow_up_rows: list[dict] = []
        self.nte_rows: list[dict] = []
        self.follow_up_nte_rows: list[dict] = []


def load_biotab_dataset(dataset_dir: Path):
    """Read all relevant tables of one biotab dataset dir.

    Returns (patients: dict[str, BiotabPatient], issues, file_manifest).
    """
    if not dataset_dir.is_dir():
        return {}, [
            {"category": "missing_biotab_dir", "file": str(dataset_dir)}
        ], []
    patients: dict[str, BiotabPatient] = {}
    issues: list[dict] = []
    manifest: list[dict] = []

    files_by_category = {cat: [] for cat in ("patient", "follow_up", "follow_up_nte", "nte")}
    ignored = []
    for path in sorted(dataset_dir.glob("*.txt")):
        category = classify_biotab_file(path.name)
        if category is None:
            ignored.append(path.name)
            manifest.append(
                {
                    "file": str(path),
                    "category": "ignored",
                    "n_records": 0,
                    "n_header_fields": 0,
                    "sha256": sha256_file(path),
                }
            )
            continue
        files_by_category[category].append(path)
        header, desc, records, file_issues = read_biotab_file(path)
        manifest.append(
            {
                "file": str(path),
                "category": category,
                "n_records": len(records),
                "n_header_fields": len(header),
                "sha256": sha256_file(path),
            }
        )
        for issue in file_issues:
            issue["source"] = SOURCE_BIOTAB
            issues.append(issue)

        cols = resolve_table_columns(header)
        if cols.get("patient_id") is None:
            issues.append(
                {"category": "missing_patient_id_column", "file": str(path), "header": header}
            )
            continue
        for record in records:
            pid = _norm(record.get(cols["patient_id"]))
            if not pid:
                issues.append(
                    {
                        "category": "missing_patient_id",
                        "file": record["_file"],
                        "line": record["_line"],
                    }
                )
                continue
            patient = patients.setdefault(pid, BiotabPatient(pid))
            record = dict(record, _cols=cols, _category=category)
            if category == "patient":
                patient.patient_rows.append(record)
            elif category == "follow_up":
                patient.follow_up_rows.append(record)
            elif category == "follow_up_nte":
                patient.follow_up_nte_rows.append(record)
            else:
                patient.nte_rows.append(record)

    if ignored:
        issues.append(
            {
                "category": "ignored_biotab_files",
                "file": str(dataset_dir),
                "detail": ", ".join(sorted(ignored)),
            }
        )
    return patients, issues, manifest


def detect_biotab_patient_set_issues(patients: dict[str, BiotabPatient]) -> list[dict]:
    """Duplicate patient rows and orphan records (ids in follow-up/nte tables
    with no patient row) — never silently merged or dropped."""
    issues = []
    for pid in sorted(patients):
        patient = patients[pid]
        if len(patient.patient_rows) > 1:
            issues.append(
                {
                    "category": "duplicate_patient_rows",
                    "patient_id": pid,
                    "detail": f"{len(patient.patient_rows)} patient rows",
                    "evidence": _evidence_json(patient.patient_rows),
                }
            )
        for category, rows in (
            ("follow_up", patient.follow_up_rows),
            ("nte", patient.nte_rows),
            ("follow_up_nte", patient.follow_up_nte_rows),
        ):
            if rows and not patient.patient_rows:
                issues.append(
                    {
                        "category": "orphan_biotab_record",
                        "patient_id": pid,
                        "detail": f"{len(rows)} {category} rows without patient row",
                        "evidence": _evidence_json(rows[:20]),
                    }
                )
    return issues


def _evidence_json(records: list[dict]) -> str:
    """Deterministic evidence snippet for a set of biotab records."""
    parts = []
    for record in records:
        cols = record.get("_cols", {})
        fields = OrderedDict()
        for norm in ("patient_id", "followup_id", "vital", "death_time", "contact_time",
                     "tumor", "nte_ind", "nte_type", "nte_time", "nte_prior_bcr"):
            col = cols.get(norm)
            if col and col in record:
                fields[col] = record[col]
        parts.append(
            OrderedDict(
                [
                    ("table", record.get("_category", "")),
                    ("file", record["_file"]),
                    ("line", record["_line"]),
                    ("fields", fields),
                ]
            )
        )
    return json.dumps(parts, ensure_ascii=False)


# ---- OS computation ----

def _status_records_biotab(patient: BiotabPatient, issues: list) -> list[dict]:
    """vital/contact records from patient + all ordinary follow-up rows."""
    records = []
    for row in patient.patient_rows + patient.follow_up_rows:
        cols = row.get("_cols", {})
        records.append(
            {
                "vital": _norm(row.get(cols.get("vital") or "")),
                "death_time": parse_days_value(
                    row.get(cols.get("death_time") or ""),
                    issues=issues,
                    where=f"{row['_file']}:{row['_line']} death",
                ),
                "contact_time": parse_days_value(
                    row.get(cols.get("contact_time") or ""),
                    issues=issues,
                    where=f"{row['_file']}:{row['_line']} contact",
                ),
                "row": row,
            }
        )
    return records


def resolve_os_from_records(records: list[dict]) -> dict:
    """OS per spec section 4. Returns event/time/basis/flags/conflicts."""
    dead_records = [r for r in records if r["vital"].lower() == "dead"]
    alive_records = [r for r in records if r["vital"].lower() == "alive"]
    conflicts = []
    flags = []

    contacts = [r["contact_time"] for r in records if r["contact_time"] is not None]

    if dead_records:
        death_times = sorted({r["death_time"] for r in dead_records if r["death_time"] is not None})
        if len(death_times) > 1:
            conflicts.append(
                {
                    "category": "status_conflict",
                    "detail": f"multiple death times: {death_times}",
                }
            )
            flags.append("multi_death_date")
        if death_times:
            return {
                "event": 1,
                "time_days": death_times[0],
                "basis": "death_days_to",
                "flags": flags,
                "conflicts": conflicts,
            }
        # explicit dead, no death time anywhere
        alive_with_contact = any(r["contact_time"] is not None for r in alive_records)
        if alive_with_contact:
            # paper STAR-methods special case: patient Alive with follow-up time,
            # later follow-up Dead without death time -> keep earlier Alive.
            flags.append("paper_rule_dead_no_time_as_censored")
            conflicts.append(
                {
                    "category": "paper_special_alive_dead_applied",
                    "detail": "Dead without death time; Alive record with contact time exists",
                }
            )
            time = max(contacts) if contacts else None
            return {
                "event": 0,
                "time_days": time,
                "basis": "paper_rule_dead_no_time_alive_contact",
                "flags": flags,
                "conflicts": conflicts,
            }
        flags.append("event_no_time")
        return {
            "event": 1,
            "time_days": None,
            "basis": "death_no_time",
            "flags": flags,
            "conflicts": conflicts,
        }

    if alive_records:
        time = max(contacts) if contacts else None
        if time is None:
            flags.append("censored_no_time")
        return {
            "event": 0,
            "time_days": time,
            "basis": "alive_max_contact" if time is not None else "alive_no_contact",
            "flags": flags,
            "conflicts": conflicts,
        }

    # no alive/dead evidence at all
    flags.append("vital_unknown")
    return {
        "event": None,
        "time_days": max(contacts) if contacts else None,
        "basis": "vital_unknown",
        "flags": flags,
        "conflicts": conflicts,
    }


def compute_os_biotab(patient: BiotabPatient) -> dict:
    parse_issues = []
    records = _status_records_biotab(patient, parse_issues)
    result = resolve_os_from_records(records)
    result["evidence"] = _evidence_json([r["row"] for r in records])
    for issue in parse_issues:
        result.setdefault("conflicts", []).append(issue)
    return result


def compute_os_json(case: dict) -> dict:
    parse_issues = []
    demographic = case.get("demographic") if isinstance(case.get("demographic"), dict) else {}
    vital = _norm(demographic.get("vital_status"))
    death_time = parse_days_value(
        demographic.get("days_to_death"), issues=parse_issues, where="demographic.days_to_death"
    )

    diagnoses = [d for d in (case.get("diagnoses") or []) if isinstance(d, dict)]
    follow_ups = [f for f in (case.get("follow_ups") or []) if isinstance(f, dict)]
    diag_contacts = [
        parse_days_value(d.get("days_to_last_follow_up"), issues=parse_issues,
                         where=f"diagnoses[{i}].days_to_last_follow_up")
        for i, d in enumerate(diagnoses)
    ]
    fu_contacts = [
        parse_days_value(f.get("days_to_follow_up"), issues=parse_issues,
                         where=f"follow_ups[{i}].days_to_follow_up")
        for i, f in enumerate(follow_ups)
    ]
    diag_max = max((t for t in diag_contacts if t is not None), default=None)
    fu_max = max((t for t in fu_contacts if t is not None), default=None)
    audit_contacts = [t for t in diag_contacts + fu_contacts if t is not None]
    audit_max = max(audit_contacts, default=None)

    # old logic (time_stats._collect_days_to_last_follow_up): diagnosis value
    # wins when present; follow_ups only used otherwise.
    old_contact = diag_max if diag_max is not None else fu_max

    flags = []
    conflicts = []
    if vital.lower() == "dead":
        if death_time is None:
            flags.append("event_no_time")
        basis = "death_days_to" if death_time is not None else "death_no_time"
        event = 1
        time = death_time
    elif vital.lower() == "alive":
        event = 0
        time = audit_max
        basis = "alive_max_contact" if time is not None else "alive_no_contact"
        if time is None:
            flags.append("censored_no_time")
        if audit_max != old_contact:
            flags.append("old_logic_contact_diff")
            conflicts.append(
                {
                    "category": "old_logic_contact_diff",
                    "detail": f"audit max={audit_max}, old logic={old_contact}",
                }
            )
    else:
        event = None
        time = audit_max
        basis = "vital_unknown"
        flags.append("vital_unknown")

    if time is not None and time <= 0:
        flags.append("zero_or_negative_time")

    evidence = [
        {"table": "demographic", "fields": OrderedDict(
            [("vital_status", demographic.get("vital_status")), ("days_to_death", demographic.get("days_to_death"))]
        )}
    ]
    for i, d in enumerate(diagnoses):
        evidence.append(
            {"table": "diagnoses", "index": i, "fields": OrderedDict(
                [("days_to_last_follow_up", d.get("days_to_last_follow_up"))]
            )}
        )
    for i, f in enumerate(follow_ups):
        evidence.append(
            {"table": "follow_ups", "index": i, "fields": OrderedDict(
                [("days_to_follow_up", f.get("days_to_follow_up"))]
            )}
        )
    for issue in parse_issues:
        conflicts.append(issue)
    return {
        "event": event,
        "time_days": time,
        "basis": basis,
        "flags": flags,
        "conflicts": conflicts,
        "evidence": json.dumps(evidence, ensure_ascii=False),
    }


# ---- NTE classification ----

def classify_nte_type(text: str):
    """Returns ("event"|"non_event"|"unknown"|"missing", tokens, unmapped)."""
    tokens = [_norm(t) for t in text.split("|")]
    tokens = [t for t in tokens if t]
    if not tokens:
        return "missing", [], []
    unmapped = [t for t in tokens if t not in KNOWN_TYPE_TOKENS]
    if any(t in EVENT_TYPE_TOKENS for t in tokens):
        return "event", tokens, unmapped
    if any(t in NON_EVENT_TYPE_TOKENS for t in tokens):
        return "non_event", tokens, unmapped
    return "unknown", tokens, unmapped


def _nte_evidence_from_row(row: dict, category: str, issues: list, followup_link: dict | None = None):
    cols = row.get("_cols", {})
    type_col = cols.get("nte_type")
    time_col = cols.get("nte_time")
    type_text = _norm(row.get(type_col)) if type_col else ""
    kind, tokens, unmapped = classify_nte_type(type_text)
    date = parse_days_value(
        row.get(time_col) or "", issues=issues, where=f"{row['_file']}:{row['_line']}"
    )
    return {
        "row": row,
        "category": category,
        "type_text": type_text,
        "tokens": tokens,
        "kind": kind,
        "date": date,
        "unmapped": unmapped,
        "followup_link": followup_link,
    }


def collect_pfi_evidence_biotab(patient: BiotabPatient):
    """All NTE event evidence for one biotab patient (spec 5.1).

    Confirmation sources: indicator YES (patient or follow_up rows), an
    explicit event-type row, or a non-shell row in an nte table that has no
    type column at all (kidney-style). Once confirmed, unknown/missing-type
    NTE rows with usable dates count as dated occurrences (paper: confirmed
    NTE with unknown type is included, and its date is the event date).

    Returns (events, notes, parse_issues).
    """
    events = []
    notes = []
    parse_issues = []

    fu_nte_by_link = {}
    for row in patient.follow_up_nte_rows:
        cols = row.get("_cols", {})
        key = (
            _norm(row.get(cols.get("patient_id") or "")),
            _norm(row.get(cols.get("followup_id") or "")),
        )
        fu_nte_by_link.setdefault(key, []).append(
            _nte_evidence_from_row(row, "follow_up_nte", parse_issues)
        )

    yes_rows = []
    patient_yes_rows = []
    for row in patient.follow_up_rows:
        cols = row.get("_cols", {})
        ind = _norm(row.get(cols.get("nte_ind") or ""))
        if ind == "YES":
            yes_rows.append(row)
        elif ind == "[Discrepancy]":
            notes.append({"category": "nte_indicator_discrepancy", "row": row})
    for row in patient.patient_rows:
        cols = row.get("_cols", {})
        ind = _norm(row.get(cols.get("nte_ind") or ""))
        if ind == "YES":
            patient_yes_rows.append(row)
        elif ind == "[Discrepancy]":
            notes.append({"category": "nte_indicator_discrepancy", "row": row})

    patient_nte_evidence = [
        _nte_evidence_from_row(row, "nte", parse_issues) for row in patient.nte_rows
    ]

    confirmed = bool(yes_rows) or bool(patient_yes_rows)

    # 1. follow_up YES rows: one occurrence per row. Date = own date, else the
    #    min usable date of barcode-linked detail rows (any kind: the YES row
    #    already confirms the NTE), else undated.
    consumed = set()
    for row in yes_rows:
        cols = row.get("_cols", {})
        time_col = cols.get("nte_time")
        own_date = parse_days_value(
            row.get(time_col) or "", issues=parse_issues,
            where=f"{row['_file']}:{row['_line']} nte",
        )
        link_key = (
            _norm(row.get(cols.get("patient_id") or "")),
            _norm(row.get(cols.get("followup_id") or "")),
        )
        linked = fu_nte_by_link.get(link_key, [])
        for e in linked:
            consumed.add(id(e["row"]))
        linked_dates = sorted({e["date"] for e in linked if e["date"] is not None})
        refs = [row] + [e["row"] for e in linked]
        if own_date is not None:
            events.append(
                {"date": own_date, "dated": True, "kind": "follow_up_yes_dated", "refs": refs}
            )
            other = [d for d in linked_dates if d != own_date]
            if other:
                notes.append(
                    {
                        "category": "nte_date_mismatch",
                        "detail": f"follow_up date={own_date}, linked dates={other}",
                        "row": row,
                    }
                )
        elif linked_dates:
            events.append(
                {
                    "date": min(linked_dates),
                    "dated": True,
                    "kind": "follow_up_yes_linked_detail",
                    "refs": refs,
                }
            )
            if len(linked_dates) > 1:
                notes.append(
                    {
                        "category": "nte_multiple_dates",
                        "detail": f"linked NTE dates under one follow_up: {linked_dates}",
                        "row": row,
                    }
                )
        else:
            events.append(
                {"date": None, "dated": False, "kind": "follow_up_yes_undated", "refs": refs}
            )
        for e in linked:
            if e["kind"] == "non_event":
                notes.append(
                    {
                        "category": "nte_indicator_type_contradiction",
                        "detail": f"indicator YES vs type {e['type_text']!r}",
                        "row": e["row"],
                    }
                )

    # 2. follow_up_nte rows not consumed by any YES link
    for link_rows in fu_nte_by_link.values():
        for detail in link_rows:
            if id(detail["row"]) in consumed:
                continue
            if detail["kind"] == "event":
                events.append(
                    {
                        "date": detail["date"],
                        "dated": detail["date"] is not None,
                        "kind": "follow_up_nte_row",
                        "refs": [detail["row"]],
                    }
                )
            elif detail["kind"] == "unknown":
                if confirmed and detail["date"] is not None:
                    events.append(
                        {
                            "date": detail["date"],
                            "dated": True,
                            "kind": "follow_up_nte_unknown_confirmed",
                            "refs": [detail["row"]],
                        }
                    )
                else:
                    notes.append(
                        {"category": "nte_type_unknown", "row": detail["row"], "type": detail["type_text"]}
                    )
            elif detail["kind"] == "non_event":
                if confirmed:
                    notes.append(
                        {
                            "category": "nte_indicator_type_contradiction",
                            "detail": f"confirmed NTE vs type {detail['type_text']!r}",
                            "row": detail["row"],
                        }
                    )
                else:
                    notes.append(
                        {"category": "nte_type_no_event", "row": detail["row"], "type": detail["type_text"]}
                    )
            elif detail["kind"] == "missing":
                if confirmed and detail["date"] is not None:
                    events.append(
                        {
                            "date": detail["date"],
                            "dated": True,
                            "kind": "follow_up_nte_missing_type_confirmed",
                            "refs": [detail["row"]],
                        }
                    )
                else:
                    notes.append({"category": "nte_type_missing_undated", "row": detail["row"]})
            for token in detail["unmapped"]:
                notes.append({"category": "nte_type_unmapped", "row": detail["row"], "token": token})

    # 3. patient-level nte rows
    for e in patient_nte_evidence:
        row = e["row"]
        if not table_non_identity_fields(row, row.get("_cols", {})):
            notes.append({"category": "nte_shell_row", "row": row})
            continue
        if e["kind"] == "event":
            events.append(
                {"date": e["date"], "dated": e["date"] is not None,
                 "kind": "patient_nte_row", "refs": [row]}
            )
        elif e["kind"] == "unknown":
            if confirmed and e["date"] is not None:
                events.append(
                    {"date": e["date"], "dated": True,
                     "kind": "patient_nte_unknown_confirmed", "refs": [row]}
                )
            else:
                notes.append({"category": "nte_type_unknown", "row": row, "type": e["type_text"]})
        elif e["kind"] == "non_event":
            if confirmed:
                notes.append(
                    {
                        "category": "nte_indicator_type_contradiction",
                        "detail": f"confirmed NTE vs type {e['type_text']!r}",
                        "row": row,
                    }
                )
            else:
                notes.append({"category": "nte_type_no_event", "row": row, "type": e["type_text"]})
        elif e["kind"] == "missing":
            has_type_col = row.get("_cols", {}).get("nte_type") is not None
            if not has_type_col and e["date"] is not None:
                # kidney-style nte table without a type column: a non-shell row
                # with a usable date records an NTE occurrence itself.
                events.append(
                    {"date": e["date"], "dated": True,
                     "kind": "patient_nte_row_no_type_col", "refs": [row]}
                )
            elif confirmed and e["date"] is not None:
                events.append(
                    {"date": e["date"], "dated": True,
                     "kind": "patient_nte_missing_type_confirmed", "refs": [row]}
                )
            else:
                notes.append({"category": "nte_type_missing_undated", "row": row})
        for token in e["unmapped"]:
            notes.append({"category": "nte_type_unmapped", "row": row, "token": token})

    # 4. patient-level indicator YES: summary flag. An occurrence of its own
    #    only when no other (dated or undated) occurrence exists; the
    #    prior_to_bcr flag is reported but does not auto-exclude the event.
    for row in patient_yes_rows:
        cols = row.get("_cols", {})
        prior_col = cols.get("nte_prior_bcr")
        prior = _norm(row.get(prior_col)) if prior_col else ""
        if prior == "YES":
            notes.append({"category": "nte_prior_to_bcr_tumor", "row": row})
        if events:
            notes.append({"category": "patient_level_yes_covered", "row": row})
        else:
            events.append(
                {"date": None, "dated": False, "kind": "patient_level_yes_only", "refs": [row]}
            )

    # dedup identical dated evidence
    dedup = {}
    for e in events:
        if e["dated"]:
            key = (e["date"],)
            if key not in dedup:
                dedup[key] = e
            else:
                dedup[key]["refs"].extend(e["refs"])
        else:
            key = (None, e["kind"])
            if key not in dedup:
                dedup[key] = e
            else:
                dedup[key]["refs"].extend(e["refs"])
    events = list(dedup.values())
    events.sort(key=lambda e: (e["date"] is None, e["date"] if e["date"] is not None else 0.0))
    return events, notes, parse_issues


def _death_status_biotab(patient: BiotabPatient, issues: list):
    """Death info from the dead record itself: (status, time, refs).

    status in {"tumor", "free", "undetermined", "no_death"}; the tumor status
    must come from the same record that says Dead (spec 5.2, 5.3).
    """
    dead_rows = []
    for row in patient.patient_rows + patient.follow_up_rows:
        cols = row.get("_cols", {})
        if _norm(row.get(cols.get("vital") or "")).lower() != "dead":
            continue
        dead_rows.append(row)
    if not dead_rows:
        return {"status": "no_death", "time": None, "refs": []}

    death_times = sorted(
        {
            parse_days_value(
                r.get(r.get("_cols", {}).get("death_time") or ""),
                issues=issues,
                where=f"{r['_file']}:{r['_line']} death",
            )
            for r in dead_rows
        }
        - {None}
    )
    time = death_times[0] if death_times else None
    tumor_values = set()
    for row in dead_rows:
        cols = row.get("_cols", {})
        tumor = _norm(row.get(cols.get("tumor") or ""))
        if tumor:
            tumor_values.add(tumor)
    if "WITH TUMOR" in tumor_values:
        status = "tumor"
    elif tumor_values and tumor_values <= {"TUMOR FREE"}:
        status = "free"
    elif not tumor_values or tumor_values <= {"[Not Available]", "[Unknown]", "[Discrepancy]"}:
        status = "undetermined"
    else:
        status = "undetermined"
    return {"status": status, "time": time, "refs": dead_rows, "tumor_values": sorted(tumor_values)}


def _resolve_pfi(events: list[dict], death: dict, contacts: list, vital: str) -> dict:
    """PFI per spec section 5. vital in {"alive", "dead", "unknown"}; censoring
    at last contact requires confirmed-alive, never assumed from unknown."""
    flags = []
    conflicts = []
    if events:
        undated = [e for e in events if not e["dated"]]
        dated_times = [e["date"] for e in events if e["dated"] and e["date"] is not None]
        if undated:
            flags.append("first_time_indeterminate")
            time = None
            basis = "nte_undated_only" if not dated_times else "nte_undated_with_dated"
            conflicts.append(
                {
                    "category": "pfi_undated_nte",
                    "detail": f"{len(undated)} undated NTE evidence records",
                }
            )
        else:
            candidates = list(dated_times)
            if death["status"] == "tumor" and death["time"] is not None:
                candidates.append(death["time"])
            time = min(candidates) if candidates else None
            basis = "nte_dated_min"
            if death["status"] == "tumor" and death["time"] is not None and time == death["time"]:
                basis = "nte_dated_min_with_tumor_death"
        event = 1
    elif death["status"] == "tumor":
        event = 1
        time = death["time"]
        basis = "tumor_death" if time is not None else "tumor_death_no_time"
        if time is None:
            flags.append("event_no_time")
    elif death["status"] == "free":
        event = 0
        time = death["time"]
        basis = "tumor_free_death"
        if time is None:
            flags.append("censored_no_time")
    elif death["status"] == "undetermined":
        event = None
        time = None
        basis = "death_tumor_undetermined"
        flags.append("death_tumor_undetermined")
        conflicts.append(
            {
                "category": "pfi_death_tumor_undetermined",
                "detail": f"dead with tumor status {death.get('tumor_values')}",
            }
        )
    elif vital == "alive":
        event = 0
        time = max(contacts, default=None)
        basis = "alive_max_contact" if time is not None else "alive_no_contact"
        if time is None:
            flags.append("censored_no_time")
    else:
        event = None
        time = None
        basis = "vital_unknown"
        flags.append("vital_unknown")
        conflicts.append(
            {
                "category": "pfi_vital_unknown",
                "detail": f"no death evidence and vital status is {vital}",
            }
        )

    if time is not None and time <= 0:
        flags.append("zero_or_negative_time")

    # NTE dated after death time enters the anomaly list (spec 7.2)
    if events and death.get("time") is not None:
        after_death = [e["date"] for e in events if e["dated"] and e["date"] is not None and e["date"] > death["time"]]
        if after_death:
            flags.append("nte_after_death")
            conflicts.append(
                {
                    "category": "nte_after_death",
                    "detail": f"NTE dates after death time {death['time']}: {sorted(after_death)}",
                }
            )
    return {"event": event, "time_days": time, "basis": basis, "flags": flags, "conflicts": conflicts}


def compute_pfi_biotab(patient: BiotabPatient) -> dict:
    events, notes, parse_issues = collect_pfi_evidence_biotab(patient)
    death = _death_status_biotab(patient, parse_issues)
    status_records = _status_records_biotab(patient, parse_issues)
    contacts = [r["contact_time"] for r in status_records if r["contact_time"] is not None]
    vitals = {r["vital"].lower() for r in status_records if r["vital"]}
    if "dead" in vitals:
        vital = "dead"
    elif "alive" in vitals:
        vital = "alive"
    else:
        vital = "unknown"
    result = _resolve_pfi(events, death, contacts, vital)
    evidence_records = []
    for e in events:
        evidence_records.extend(e["refs"])
    evidence_records.extend(death["refs"])
    for n in notes:
        if "row" in n:
            evidence_records.append(n["row"])
    # stable, deduped evidence
    seen = set()
    unique_records = []
    for r in evidence_records:
        key = (r["_file"], r["_line"])
        if key in seen:
            continue
        seen.add(key)
        unique_records.append(r)
    unique_records.sort(key=lambda r: (r["_file"], r["_line"]))
    result["evidence"] = _evidence_json(unique_records)
    result["notes"] = notes
    for issue in parse_issues:
        result.setdefault("conflicts", []).append(issue)
    return result


def compute_pfi_json(case: dict) -> dict:
    parse_issues = []
    demographic = case.get("demographic") if isinstance(case.get("demographic"), dict) else {}
    vital = _norm(demographic.get("vital_status"))
    death_time = parse_days_value(
        demographic.get("days_to_death"), issues=parse_issues, where="demographic.days_to_death"
    )

    diagnoses = [d for d in (case.get("diagnoses") or []) if isinstance(d, dict)]
    follow_ups = [f for f in (case.get("follow_ups") or []) if isinstance(f, dict)]

    events = []
    notes = []
    evidence = []

    for i, f in enumerate(follow_ups):
        por = _norm(f.get("progression_or_recurrence")).lower()
        if por == "yes":
            dates = [
                t
                for t in (
                    parse_days_value(f.get("days_to_progression"), issues=parse_issues,
                                     where=f"follow_ups[{i}].days_to_progression"),
                    parse_days_value(f.get("days_to_recurrence"), issues=parse_issues,
                                     where=f"follow_ups[{i}].days_to_recurrence"),
                )
                if t is not None
            ]
            date = min(dates) if dates else None
            events.append(
                {
                    "date": date,
                    "dated": date is not None,
                    "kind": "json_follow_up_yes",
                    "refs": [f"follow_ups[{i}]"],
                }
            )
            if date is None:
                notes.append({"category": "pfi_undated_nte", "where": f"follow_ups[{i}]"})
        elif por and por not in ("none", "no"):
            notes.append({"category": "progression_or_recurrence_unknown", "where": f"follow_ups[{i}]", "value": f.get("progression_or_recurrence")})
        evidence.append(
            {"table": "follow_ups", "index": i, "fields": OrderedDict(
                [
                    ("days_to_follow_up", f.get("days_to_follow_up")),
                    ("progression_or_recurrence", f.get("progression_or_recurrence")),
                    ("progression_or_recurrence_type", f.get("progression_or_recurrence_type")),
                    ("days_to_progression", f.get("days_to_progression")),
                    ("days_to_recurrence", f.get("days_to_recurrence")),
                    ("disease_response", f.get("disease_response")),
                ]
            )}
        )

    for i, d in enumerate(diagnoses):
        por = _norm(d.get("progression_or_recurrence")).lower()
        rec = parse_days_value(
            d.get("days_to_recurrence"), issues=parse_issues,
            where=f"diagnoses[{i}].days_to_recurrence",
        )
        if por == "yes":
            events.append(
                {
                    "date": rec,
                    "dated": rec is not None,
                    "kind": "json_diagnosis_yes",
                    "refs": [f"diagnoses[{i}]"],
                }
            )
            if rec is None:
                notes.append({"category": "pfi_undated_nte", "where": f"diagnoses[{i}]"})
        elif rec is not None:
            notes.append({"category": "diagnosis_recurrence_no_yes_flag", "where": f"diagnoses[{i}]", "days_to_recurrence": rec})

    # Death record tumor status. JSON has no vital_status on follow_ups: GDC
    # records the death update as a follow_up whose days_to_follow_up equals
    # days_to_death, so the death-day follow_up is the JSON analogue of the
    # BCR death record (spec 5.2 "检查死亡记录中的肿瘤状态,并核对相关随访的
    # 临床时间"). Informative diagnoses[].last_known_disease_status values are
    # added as a second tumor-status source (spec 5.1 field table). Cases
    # without a death-day follow_up stay undetermined and are reported with
    # the nearest available statuses (no cross-record inference).
    death = {"status": "no_death", "time": None, "refs": []}
    if vital.lower() == "dead":
        if death_time is not None:
            matched = [
                f for f in follow_ups
                if parse_days_value(f.get("days_to_follow_up"), issues=parse_issues) == death_time
            ]
            responses = {_norm(f.get("disease_response")) for f in matched}
            dx_statuses = {_norm(d.get("last_known_disease_status")) for d in diagnoses}
            dx_statuses -= {"", "not reported", "none", "unknown", "no", "na", "n/a"}
            if any("with tumor" in s.lower() for s in dx_statuses):
                responses.add("WT-With Tumor")
            if any("tumor free" in s.lower() or "disease free" in s.lower() for s in dx_statuses):
                responses.add("TF-Tumor Free")
            if "WT-With Tumor" in responses and "TF-Tumor Free" in responses:
                death = {
                    "status": "undetermined",
                    "time": death_time,
                    "refs": [f"death-day sources conflict: {sorted(responses)}"],
                    "tumor_values": sorted(responses),
                }
            elif "WT-With Tumor" in responses:
                death = {
                    "status": "tumor",
                    "time": death_time,
                    "refs": [f"follow_ups matched at {death_time}: {sorted(responses)}"],
                }
            elif responses and responses <= {"TF-Tumor Free"}:
                death = {
                    "status": "free",
                    "time": death_time,
                    "refs": [f"follow_ups matched at {death_time}: {sorted(responses)}"],
                }
            else:
                death = {
                    "status": "undetermined",
                    "time": death_time,
                    "refs": [f"death-day statuses: {sorted(responses)}"],
                    "tumor_values": sorted(responses),
                }
                if not matched:
                    fu_days = sorted(
                        {
                            t
                            for f in follow_ups
                            if (t := parse_days_value(f.get("days_to_follow_up"), issues=parse_issues)) is not None
                        }
                    )
                    notes.append(
                        {
                            "category": "json_death_followup_unmatched",
                            "detail": f"no follow_up at death day {death_time}; follow_up days: {fu_days}",
                        }
                    )
        else:
            death = {"status": "undetermined", "time": None, "refs": ["dead without days_to_death"], "tumor_values": []}

    contacts = []
    for i, d in enumerate(diagnoses):
        t = parse_days_value(
            d.get("days_to_last_follow_up"), issues=parse_issues,
            where=f"diagnoses[{i}].days_to_last_follow_up",
        )
        if t is not None:
            contacts.append(t)
    for i, f in enumerate(follow_ups):
        t = parse_days_value(
            f.get("days_to_follow_up"), issues=parse_issues,
            where=f"follow_ups[{i}].days_to_follow_up",
        )
        if t is not None:
            contacts.append(t)

    vital_class = vital.lower() if vital.lower() in ("alive", "dead") else "unknown"
    result = _resolve_pfi(events, death, contacts, vital_class)
    for n in notes:
        result.setdefault("notes", []).append(n)
    for issue in parse_issues:
        result.setdefault("conflicts", []).append(issue)
    evidence.append(
        {"table": "demographic", "fields": OrderedDict(
            [("vital_status", demographic.get("vital_status")), ("days_to_death", demographic.get("days_to_death"))]
        )}
    )
    result["evidence"] = json.dumps(evidence, ensure_ascii=False)
    return result


# ---- JSON case loading ----

def load_json_cases(json_path: Path):
    """Load raw JSON cases; duplicate submitter_ids are reported, not masked."""
    issues = []
    with open(json_path, "r", encoding="utf-8") as f:
        cases = json.load(f)
    by_patient = {}
    for index, case in enumerate(cases):
        pid = _norm(case.get("submitter_id"))
        if not pid:
            issues.append({"category": "json_missing_submitter_id", "index": index})
            continue
        if pid in by_patient:
            issues.append(
                {
                    "category": "json_duplicate_id",
                    "patient_id": pid,
                    "detail": f"duplicate submitter_id at index {index}",
                }
            )
            continue
        by_patient[pid] = case
    return by_patient, issues


# ---- output builders ----

def _patients_row(source, dataset, patient_id, endpoint, result) -> OrderedDict:
    return OrderedDict(
        [
            ("source", source),
            ("dataset", dataset),
            ("patient_id", patient_id),
            ("endpoint", endpoint),
            ("event", result.get("event") if result.get("event") is not None else ""),
            ("time_days", result.get("time_days") if result.get("time_days") is not None else ""),
            ("basis", result.get("basis", "")),
            ("flags", ",".join(result.get("flags", []))),
            ("evidence", result.get("evidence", "")),
        ]
    )


def _counts(results: list[dict]) -> OrderedDict:
    n_event = sum(1 for r in results if r.get("event") == 1)
    n_censored = sum(1 for r in results if r.get("event") == 0)
    n_unknown = sum(1 for r in results if r.get("event") is None)
    n_event_no_time = sum(1 for r in results if r.get("event") == 1 and r.get("time_days") is None)
    n_censored_no_time = sum(1 for r in results if r.get("event") == 0 and r.get("time_days") is None)
    n_event_complete = sum(1 for r in results if r.get("event") == 1 and r.get("time_days") is not None)
    n_censored_complete = sum(1 for r in results if r.get("event") == 0 and r.get("time_days") is not None)
    n_gt_le_0 = sum(1 for r in results if r.get("time_days") is not None and r.get("time_days") <= 0)
    n_gt_lt_0 = sum(1 for r in results if r.get("time_days") is not None and r.get("time_days") < 0)
    return OrderedDict(
        [
            ("n_patients", len(results)),
            ("n_event", n_event),
            ("n_censored", n_censored),
            ("n_unknown", n_unknown),
            ("n_event_no_time", n_event_no_time),
            ("n_censored_no_time", n_censored_no_time),
            ("n_event_complete", n_event_complete),
            ("n_censored_complete", n_censored_complete),
            ("n_gt_le_0", n_gt_le_0),
            ("n_gt_lt_0", n_gt_lt_0),
        ]
    )


def build_table3_comparison(
    per_dataset: dict,
    dataset_names: list,
) -> pd.DataFrame:
    rows = []
    for name in dataset_names:
        short = dataset_short(name)
        paper = PAPER_TABLE3.get(short)
        for source in SOURCES:
            for endpoint in ENDPOINTS:
                results = per_dataset.get((name, source, endpoint)) or []
                row = OrderedDict([("source", source), ("dataset", short), ("endpoint", endpoint)])
                if endpoint == ENDPOINT_PFI and short == "LAML":
                    row.update(
                        OrderedDict(
                            [
                                ("n_patients", ""),
                                ("n_event", ""),
                                ("n_censored", ""),
                                ("n_unknown", ""),
                                ("n_event_no_time", ""),
                                ("n_censored_no_time", ""),
                                ("n_event_complete", ""),
                                ("n_censored_complete", ""),
                                ("n_gt_le_0", ""),
                                ("n_gt_lt_0", ""),
                                ("paper_n", ""),
                                ("paper_event", ""),
                                ("paper_censored", ""),
                                ("diff_n", ""),
                                ("diff_event", ""),
                                ("diff_censored", ""),
                            ]
                        )
                    )
                    rows.append(row)
                    continue
                counts = _counts(results)
                row.update(counts)
                if paper is None:
                    row.update(
                        OrderedDict(
                            [
                                ("paper_n", ""),
                                ("paper_event", ""),
                                ("paper_censored", ""),
                                ("diff_n", ""),
                                ("diff_event", ""),
                                ("diff_censored", ""),
                            ]
                        )
                    )
                    rows.append(row)
                    continue
                if endpoint == ENDPOINT_PFI:
                    paper_n, paper_event, paper_censored = paper[0], paper[3], paper[4]
                else:
                    paper_n, paper_event, paper_censored = paper[0], paper[1], paper[2]
                row.update(
                    OrderedDict(
                        [
                            ("paper_n", paper_n),
                            ("paper_event", paper_event),
                            ("paper_censored", paper_censored),
                            ("diff_n", counts["n_patients"] - paper_n),
                            ("diff_event", counts["n_event"] - paper_event),
                            ("diff_censored", counts["n_censored"] - paper_censored),
                        ]
                    )
                )
                rows.append(row)
    return pd.DataFrame(rows)


# note categories that are normal negative/summary evidence, not discrepancies
_NOTE_CATEGORIES_SKIP = frozenset(
    {"patient_level_yes_covered", "nte_type_no_event"}
)


def build_discrepancies(
    per_dataset: dict,
    dataset_names: list,
    dataset_issues: dict,
    cross_source_rows: list,
    patient_sets: dict,
) -> pd.DataFrame:
    rows = []

    for name in dataset_names:
        short = dataset_short(name)
        for issue in dataset_issues.get(name, []):
            rows.append(
                OrderedDict(
                    [
                        ("category", issue.get("category", "")),
                        ("source", issue.get("source", "")),
                        ("dataset", short),
                        ("patient_id", issue.get("patient_id", "")),
                        ("detail", issue.get("detail", "")),
                        ("evidence", issue.get("evidence", "")),
                    ]
                )
            )
        for source in SOURCES:
            for endpoint in ENDPOINTS:
                results = per_dataset.get((name, source, endpoint)) or []
                for result in results:
                    for conflict in result.get("conflicts", []):
                        rows.append(
                            OrderedDict(
                                [
                                    ("category", conflict.get("category", "")),
                                    ("source", source),
                                    ("dataset", short),
                                    ("patient_id", result.get("patient_id", "")),
                                    ("detail", f"{endpoint}: {conflict.get('detail', '')}"),
                                    ("evidence", result.get("evidence", "")),
                                ]
                            )
                        )
                    for note in result.get("notes", []):
                        if note.get("category") in _NOTE_CATEGORIES_SKIP:
                            continue
                        where = note.get("where", "")
                        if "row" in note:
                            row_rec = note["row"]
                            where = f"{row_rec['_file']}:{row_rec['_line']}"
                            evidence = _evidence_json([row_rec])
                        else:
                            evidence = result.get("evidence", "")
                        rows.append(
                            OrderedDict(
                                [
                                    ("category", note.get("category", "")),
                                    ("source", source),
                                    ("dataset", short),
                                    ("patient_id", result.get("patient_id", "")),
                                    ("detail", f"{endpoint}: {note.get('detail') or note.get('type') or note.get('token') or note.get('value') or where}"),
                                    ("evidence", evidence),
                                ]
                            )
                        )

        json_set = patient_sets.get((name, SOURCE_JSON), set())
        biotab_set = patient_sets.get((name, SOURCE_BIOTAB), set())
        for pid in sorted(json_set - biotab_set):
            rows.append(
                OrderedDict(
                    [
                        ("category", "patient_set_json_only"),
                        ("source", SOURCE_JSON),
                        ("dataset", short),
                        ("patient_id", pid),
                        ("detail", "present in JSON, absent in biotab patient table"),
                        ("evidence", ""),
                    ]
                )
            )
        for pid in sorted(biotab_set - json_set):
            rows.append(
                OrderedDict(
                    [
                        ("category", "patient_set_biotab_only"),
                        ("source", SOURCE_BIOTAB),
                        ("dataset", short),
                        ("patient_id", pid),
                        ("detail", "present in biotab patient table, absent in JSON"),
                        ("evidence", ""),
                    ]
                )
            )

    for row in cross_source_rows:
        rows.append(
            OrderedDict(
                [
                    ("category", "cross_source_mismatch"),
                    ("source", "both"),
                    ("dataset", row["dataset"]),
                    ("patient_id", row["patient_id"]),
                    ("detail", row["detail"]),
                    ("evidence", row["evidence"]),
                ]
            )
        )
    return pd.DataFrame(rows)


# ---- audit driver ----

def _audit_one_dataset(name: str, datasets: dict, audit_issues: dict):
    """Compute OS/PFI for both sources of one dataset.

    Returns (per_dataset_entries, patient_sets, cross_source_rows).
    """
    short = dataset_short(name)
    entries = {}
    patient_sets = {}
    cross_rows = []

    # biotab
    bdir = biotab_dir_for(name)
    patients, biotab_issues, manifest = load_biotab_dataset(bdir)
    for issue in biotab_issues:
        issue.setdefault("source", SOURCE_BIOTAB)
    audit_issues.setdefault(name, []).extend(biotab_issues)
    audit_issues.setdefault(name, []).extend(detect_biotab_patient_set_issues(patients))
    patient_sets[(name, SOURCE_BIOTAB)] = set(patients.keys())

    biotab_results = {ENDPOINT_OS: [], ENDPOINT_PFI: []}
    for pid in sorted(patients):
        patient = patients[pid]
        os_result = compute_os_biotab(patient)
        os_result["patient_id"] = pid
        biotab_results[ENDPOINT_OS].append(os_result)
        if short == "LAML":
            pfi_result = {
                "event": None,
                "time_days": None,
                "basis": "not_applicable",
                "flags": ["not_applicable"],
                "conflicts": [],
                "evidence": "",
                "notes": [],
                "patient_id": pid,
            }
        else:
            pfi_result = compute_pfi_biotab(patient)
            pfi_result["patient_id"] = pid
        biotab_results[ENDPOINT_PFI].append(pfi_result)
    entries[(name, SOURCE_BIOTAB, ENDPOINT_OS)] = biotab_results[ENDPOINT_OS]
    entries[(name, SOURCE_BIOTAB, ENDPOINT_PFI)] = biotab_results[ENDPOINT_PFI]

    # json
    json_path = Path(datasets[name]["clinic_files"][0])
    cases, json_issues = load_json_cases(json_path)
    for issue in json_issues:
        issue.setdefault("source", SOURCE_JSON)
    audit_issues.setdefault(name, []).extend(json_issues)
    patient_sets[(name, SOURCE_JSON)] = set(cases.keys())

    json_results = {ENDPOINT_OS: [], ENDPOINT_PFI: []}
    for pid in sorted(cases):
        case = cases[pid]
        os_result = compute_os_json(case)
        os_result["patient_id"] = pid
        json_results[ENDPOINT_OS].append(os_result)
        if short == "LAML":
            pfi_result = {
                "event": None,
                "time_days": None,
                "basis": "not_applicable",
                "flags": ["not_applicable"],
                "conflicts": [],
                "evidence": "",
                "notes": [],
                "patient_id": pid,
            }
        else:
            pfi_result = compute_pfi_json(case)
            pfi_result["patient_id"] = pid
        json_results[ENDPOINT_PFI].append(pfi_result)
    entries[(name, SOURCE_JSON, ENDPOINT_OS)] = json_results[ENDPOINT_OS]
    entries[(name, SOURCE_JSON, ENDPOINT_PFI)] = json_results[ENDPOINT_PFI]

    # cross-source comparison on common patients
    common = sorted(patient_sets[(name, SOURCE_BIOTAB)] & patient_sets[(name, SOURCE_JSON)])
    for endpoint in ENDPOINTS:
        if short == "LAML" and endpoint == ENDPOINT_PFI:
            continue
        biotab_by = {r["patient_id"]: r for r in entries[(name, SOURCE_BIOTAB, endpoint)]}
        json_by = {r["patient_id"]: r for r in entries[(name, SOURCE_JSON, endpoint)]}
        for pid in common:
            b = biotab_by[pid]
            j = json_by[pid]
            if b["event"] != j["event"]:
                cross_rows.append(
                    {
                        "dataset": short,
                        "patient_id": pid,
                        "detail": f"{endpoint}: biotab event={b['event']} time={b['time_days']} vs json event={j['event']} time={j['time_days']}",
                        "evidence": json.dumps({"biotab": b.get("evidence"), "json": j.get("evidence")}, ensure_ascii=False),
                    }
                )
            elif b["event"] is not None and j["event"] is not None and b["time_days"] != j["time_days"]:
                cross_rows.append(
                    {
                        "dataset": short,
                        "patient_id": pid,
                        "detail": f"{endpoint}: time differs biotab={b['time_days']} json={j['time_days']} (same event={b['event']})",
                        "evidence": json.dumps({"biotab": b.get("evidence"), "json": j.get("evidence")}, ensure_ascii=False),
                    }
                )
    return entries, patient_sets, cross_rows, manifest


def build_patients_table(per_dataset: dict, dataset_names: list) -> pd.DataFrame:
    rows = []
    for name in dataset_names:
        short = dataset_short(name)
        for source in SOURCES:
            for endpoint in ENDPOINTS:
                for result in per_dataset.get((name, source, endpoint)) or []:
                    rows.append(_patients_row(source, short, result["patient_id"], endpoint, result))
    return pd.DataFrame(rows)


def build_run_config(
    dataset_names: list,
    datasets: dict,
    per_dataset: dict,
    comparison: pd.DataFrame,
    discrepancies: pd.DataFrame,
    command: str,
    datasets_config: str,
    manifests: dict,
) -> dict:
    config_path = Path(datasets_config).resolve()
    inputs = {
        "datasets_config": {
            "path": str(config_path),
            "sha256": sha256_file(config_path),
        },
        "biotab_root": str(BIOTAB_ROOT),
        "json_files": {},
        "biotab_files": {},
    }
    for name in dataset_names:
        short = dataset_short(name)
        json_path = Path(datasets[name]["clinic_files"][0])
        inputs["json_files"][short] = {
            "path": str(json_path),
            "sha256": sha256_file(json_path),
        }
        inputs["json_files"][short]["biotab_dir"] = str(biotab_dir_for(name))
        for entry in manifests.get(name, []):
            inputs["biotab_files"].setdefault(short, []).append(entry)

    # table3 reproduction conclusion (deterministic, data-based)
    mismatched = []
    n_compared = 0
    for _, row in comparison.iterrows():
        if row.get("endpoint") == ENDPOINT_PFI and row.get("dataset") == "LAML":
            continue
        if row.get("source") != SOURCE_BIOTAB:
            continue
        if pd.isna(row.get("paper_n")):
            continue
        n_compared += 1
        for col in ("diff_n", "diff_event", "diff_censored"):
            value = row.get(col)
            if pd.isna(value) or value == "":
                continue
            if int(value) != 0:
                mismatched.append(
                    f"{row['dataset']}/{row['endpoint']}/{col}={int(value)}"
                )
    table3_status = "complete" if (n_compared and not mismatched) else "partial"

    return {
        "rules_version": RULES_VERSION,
        "purpose": "Liu2018 Table 3 OS/PFI audit (spec: z_notes/protocol0_cohort_selection/OS_PFI实现与Liu2018表3核对说明.md)",
        "scope": {
            "datasets": [dataset_short(n) for n in dataset_names],
            "excluded_from_all": ["MMRF", "CPTAC"],
        },
        "inputs": inputs,
        "field_mapping": {
            "biotab_candidates": {k: list(v) for k, v in FIELD_CANDIDATES.items()},
            "notes": [
                "per-table resolution: first candidate column present in that table wins",
                "days_to_new_tumor_event_after_initial_treatment confirmed as alias of "
                "new_tumor_event_dx_days_to via description rows",
                "parse_issue_policy: numeric parse failures are always recorded "
                "(discrepancies.csv category parse_failure), never silently treated "
                "as missing",
            ],
        },
        "type_enums": {
            "biotab_new_tumor_event_type_event_tokens": sorted(EVENT_TYPE_TOKENS),
            "biotab_new_tumor_event_type_non_event_tokens": sorted(NON_EVENT_TYPE_TOKENS),
            "missing_codes": sorted(MISSING_CODES),
            "json_progression_or_recurrence": ["Yes", "None", "No"],
            "json_death_tumor_mapping": {
                "WT-With Tumor": "tumor death",
                "TF-Tumor Free": "tumor-free death",
                "other/unknown": "undetermined",
            },
        },
        "json_death_status_rule": {
            "primary_source": (
                "follow_ups[].disease_response of follow_ups whose days_to_follow_up "
                "equals days_to_death; GDC records the death update as a follow_up "
                "at the death day, so the death-day follow_up is the JSON analogue "
                "of the BCR death record (spec 5.2: check the tumor status of the "
                "death record and cross-check the clinical time of related "
                "follow-ups)"
            ),
            "secondary_source": (
                "informative diagnoses[].last_known_disease_status values "
                "(with-tumor-like / tumor-free-like; spec 5.1 field table)"
            ),
            "conflict_policy": "WT and TF both present -> undetermined, reported",
            "no_death_day_followup_policy": (
                "undetermined; reported in discrepancies with the nearest follow_up "
                "days (cross-record inference is not applied, spec 5.2)"
            ),
        },
        "nte_confirmation_rule": {
            "summary": (
                "NTE occurrence is confirmed by indicator YES (patient or follow_up "
                "rows), by an explicit event-type row, or by a non-shell row in an "
                "nte table that has no type column (kidney-style). Confirmed NTEs "
                "with unknown/missing type are included, and their usable dates are "
                "event dates (paper: confirmed NTE with unknown type is included)."
            ),
            "prior_to_bcr_policy": (
                "new_tumor_event_prior_to_bcr_tumor=YES is reported but does not "
                "auto-exclude: the indicator field itself is defined as "
                "new_tumor_event_after_initial_treatment, and prior-to-specimen is "
                "not proven to be prior to the PFI diagnosis anchor"
            ),
        },
        "environment": {
            "python": sys.version.split()[0],
            "python_full": sys.version,
            "pandas": pd.__version__,
            "platform": platform.platform(),
            "cwd": str(Path.cwd()),
            "command": command,
        },
        "conclusions": {
            "implementation_validation": "audit rules applied to all configured datasets without internal errors",
            "table3_reproduction": table3_status,
            "mismatch_detail": mismatched,
        },
        "n_discrepancy_rows": len(discrepancies),
    }


def run_audit(datasets_config: str, dataset_arg: str, out_root: str) -> dict:
    datasets = load_dataset_configs(datasets_config)
    selected = resolve_dataset_names(dataset_arg, datasets)
    excluded = [n for n in selected if not n.startswith("TCGA")]
    dataset_names = [n for n in selected if n.startswith("TCGA")]
    if excluded:
        print(f"[audit] 排除非 TCGA 数据集: {excluded}")
    if not dataset_names:
        raise ValueError("audit 模式没有可处理的 TCGA 数据集")

    out_dir = Path(out_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_dataset: dict = {}
    patient_sets: dict = {}
    audit_issues: dict = {}
    all_cross_rows = []
    manifests: dict = {}

    for name in dataset_names:
        print(f"[audit] {name}")
        entries, pset, cross_rows, manifest = _audit_one_dataset(name, datasets, audit_issues)
        per_dataset.update(entries)
        patient_sets.update(pset)
        all_cross_rows.extend(cross_rows)
        manifests[name] = manifest

    patients_df = build_patients_table(per_dataset, dataset_names)
    patients_path = out_dir / "patients.csv"
    patients_df.to_csv(patients_path, index=False)

    comparison = build_table3_comparison(per_dataset, dataset_names)
    comparison_path = out_dir / "table3_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    discrepancies = build_discrepancies(
        per_dataset, dataset_names, audit_issues, all_cross_rows, patient_sets
    )
    discrepancies_path = out_dir / "discrepancies.csv"
    discrepancies.to_csv(discrepancies_path, index=False)

    command = " ".join(sys.argv)
    run_config = build_run_config(
        dataset_names, datasets, per_dataset, comparison, discrepancies, command,
        datasets_config=datasets_config,
        manifests=manifests,
    )
    config_path = out_dir / "run_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    # print per-source summaries
    print()
    print(f"patients.csv: {patients_path} ({len(patients_df)} rows)")
    print(f"table3_comparison.csv: {comparison_path} ({len(comparison)} rows)")
    print(f"discrepancies.csv: {discrepancies_path} ({len(discrepancies)} rows)")
    n_biotab_files = sum(len(v) for v in manifests.values())
    print(f"run_config.json: {config_path} (biotab files hashed: {n_biotab_files})")
    print()
    for source in SOURCES:
        source_comp = comparison[comparison["source"] == source]
        n_datasets = source_comp["dataset"].nunique()
        n_patient_rows = len(patients_df[patients_df["source"] == source])
        full_match = int(
            (
                (source_comp["diff_n"].fillna(0) == 0)
                & (source_comp["diff_event"].fillna(0) == 0)
                & (source_comp["diff_censored"].fillna(0) == 0)
            ).sum()
        )
        print(
            f"[audit] source={source}: {n_datasets} datasets, "
            f"{n_patient_rows} patient rows, "
            f"{full_match}/{n_datasets * 2} endpoint rows fully match paper table3"
        )
    if discrepancies.empty or "category" not in discrepancies.columns:
        unresolved = 0
    else:
        unresolved = len(
            discrepancies[discrepancies["category"].isin(
                {"status_conflict", "pfi_undated_nte", "pfi_death_tumor_undetermined",
                 "nte_type_unknown", "nte_type_unmapped", "cross_source_mismatch",
                 "nte_type_missing_undated"}
            )]
        )
    print(f"[audit] unresolved discrepancy rows: {unresolved} / {len(discrepancies)}")
    print(
        f"[audit] conclusions: implementation_validation="
        f"{run_config['conclusions']['implementation_validation']!r}, "
        f"table3_reproduction={run_config['conclusions']['table3_reproduction']!r}"
    )
    print()
    print(comparison.to_string(index=False))
    return {
        "patients": patients_df,
        "comparison": comparison,
        "discrepancies": discrepancies,
        "run_config": run_config,
        "out_dir": out_dir,
    }
