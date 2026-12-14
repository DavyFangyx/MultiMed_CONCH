"""实验三管线:臂名解析、分层配对 bootstrap、投影与固定臂作业构建(纯 CPU,无 torch)。"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import exp3_compare as compare  # noqa: E402
import exp3_enqueue_arms  # noqa: E402
import exp3_paper_projection as projection  # noqa: E402


def _patients(n=20, seed=0):
    rng = np.random.default_rng(seed)
    return {
        str(i): {
            "patient_id": str(i),
            "time": float(i + 1),
            "event": int(i % 3 == 0),
            "risk": float(rng.normal()),
        }
        for i in range(n)
    }


def test_arm_from_scheme():
    assert compare._arm_from_scheme("exp3_full_lm0_TCGA-GBM") == "FULL"
    assert compare._arm_from_scheme("exp3_full_lm0_TCGA-GBM__coxconv") == "FULL"
    assert compare._arm_from_scheme("exp3_work_lm0_MULTISURV_TCGA-GBM") == "MULTISURV"
    assert compare._arm_from_scheme("exp3_work_lm0_MMSURV_TCGA_LIHC__coxconv") == "MMSURV"
    with pytest.raises(ValueError):
        compare._arm_from_scheme("greedy_lm0_TCGA-GBM")


def test_stratified_picks_preserves_event_counts():
    rng = np.random.default_rng(0)
    patients = list(_patients().values())
    picks = compare._stratified_picks(rng, patients)
    assert len(picks) == len(patients)
    by_id = {p["patient_id"]: p for p in patients}
    n_events = sum(1 for p in patients if p["event"] == 1)
    n_picked = sum(1 for pid in picks if by_id[pid]["event"] == 1)
    assert n_picked == n_events


def test_point_and_ci_matches_direct_mean():
    folds = {0: _patients(30, 1), 1: _patients(30, 2)}
    result = compare._point_and_ci(folds, n_bootstrap=50, seed=0)
    expected = np.mean([compare._cindex(list(folds[f].values())) for f in (0, 1)])
    assert abs(result["mean"] - expected) < 1e-9
    assert len(result["ci"]) == 2 and result["ci"][0] <= result["ci"][1]


def test_paired_delta_requires_same_patients():
    folds_a = {0: _patients(20, 1)}
    folds_b = {0: {str(int(pid) + 100): item for pid, item in _patients(20, 2).items()}}
    with pytest.raises(ValueError):
        compare._paired_delta(folds_a, folds_b, n_bootstrap=10, seed=0)


def test_paired_delta_same_patients_ok():
    base = _patients(20, 1)
    twin = {pid: dict(item) for pid, item in base.items()}
    for item in twin.values():
        item["risk"] = item["risk"] + 1.0
    result = compare._paired_delta({0: base}, {0: twin}, n_bootstrap=10, seed=0)
    assert abs(result["point"]) < 1e-9  # 风险平移不改变 C


def test_paired_delta_outcome_mismatch_rejected():
    base = _patients(20, 1)
    altered = {pid: {**item, "event": 1 - item["event"]} for pid, item in base.items()}
    with pytest.raises(ValueError):
        compare._paired_delta({0: base}, {0: altered}, n_bootstrap=10, seed=0)


def test_paper_projection_excludes_alignment_and_management():
    classification = {
        "demographic.age_at_index": {"category": "D", "subcategory": ""},
        "demographic.sex_at_birth": {"category": "D", "subcategory": ""},
        "diagnosis.ajcc_pathologic_stage": {"category": "D", "subcategory": ""},
        "diagnosis.ajcc_staging_system_edition": {"category": "M", "subcategory": ""},
        "case.project_id": {"category": "M", "subcategory": "标识符"},
        "demographic.race": {"category": "D", "subcategory": ""},
    }
    template = [
        "demographic.age_at_index", "demographic.sex_at_birth",
        "diagnoses[].ajcc_pathologic_stage", "project.project_id",
    ]
    pool = [
        "demographic.age_at_index", "demographic.sex_at_birth",
        "diagnoses[].ajcc_pathologic_stage",
    ]
    result = projection.project_work(template, pool, classification)
    assert result["kept"] == [
        "demographic.age_at_index", "demographic.sex_at_birth",
        "diagnoses[].ajcc_pathologic_stage",
    ]
    excluded = {item["field"]: item["reason"] for item in result["excluded"]}
    assert excluded["project.project_id"].startswith("role:")
    # M 类字段须报类别排除;不在池中的 D/P 字段逐项报 not_in_formal_pool
    template2 = template + ["diagnoses[].ajcc_staging_system_edition",
                            "demographic.race"]
    result2 = projection.project_work(template2, pool, classification)
    excluded2 = {item["field"]: item["reason"] for item in result2["excluded"]}
    assert excluded2["diagnoses[].ajcc_staging_system_edition"].startswith("category:")
    assert excluded2["demographic.race"] == "not_in_formal_pool"


def test_enqueue_jobs_cover_full_and_papers(tmp_path):
    import exp3_enqueue_arms as enqueue
    jobs = enqueue.build_jobs(
        ["TCGA-GBM"], ROOT / "results" / "field_pool_inventory_20261202_RSTATE",
        ["mlp_clinic_flatten", "snn_clinic_flatten", "clinic_cox"],
        ROOT / "results" / "exp3_paper_projection_20261204",
        tmp_path, max_epochs=12,
    )
    ready = [job for job in jobs if job.get("status") == "ready"]
    assert len(ready) == 15
    arms = {job["arm"] for job in ready}
    assert arms == {"full", "paper:MULTISURV", "paper:SURVPGC", "paper:MMSURV",
                    "paper:INTEGRATIVE_DNN"}
    for job in ready:
        if job["modality"] == "clinic_cox":
            assert job["onehot_fields"] and job["onehot_snapshot"]
            assert job["scheme"].endswith("__coxconv")
        else:
            assert job["scheme"].startswith("exp3_") and "__coxconv" not in job["scheme"]
    full_jobs = [job for job in ready if job["arm"] == "full"]
    assert all(job["field_full"] for job in full_jobs)
    paper_jobs = [job for job in ready if job["arm"] != "full"]
    assert all(job.get("field_template") for job in paper_jobs)
    assert all(job["fixed_final_epoch"] for job in ready)
