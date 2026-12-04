from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLINIC_ROOT = PROJECT_ROOT / "Clinic_Analyzer"
if str(CLINIC_ROOT) not in sys.path:
    sys.path.insert(0, str(CLINIC_ROOT))

from models.model_single_clinic import CoxClinic, MLPClinic, SNNClinic  # noqa: E402
from models.model_SurvGC_foundation import SurvGC_F  # noqa: E402


def test_mlp_mean_uses_mask_denominator() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 4, 8)
    mask = torch.tensor([[True, True, False, False]])
    model = MLPClinic(input_dim=8, n_classes=4, clinic_num_tokens=4,
                      pooling="mean", projection_dim=16)
    model.eval()
    with torch.no_grad():
        masked = model(x_clinic=x, clinic_mask=mask)
        h = model.token_net(x[:, :2, :])
        reference = model.classifier(h.mean(dim=1))
    assert torch.allclose(masked, reference, atol=1e-6)


def test_mlp_flatten_masks_tokens() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 4, 8)
    mask = torch.tensor([[True, True, False, False]])
    model = MLPClinic(input_dim=8, n_classes=4, clinic_num_tokens=4,
                      pooling="flatten", projection_dim=16)
    model.eval()
    with torch.no_grad():
        masked = model(x_clinic=x, clinic_mask=mask)
        h = model.token_net(x)
        reference = model.classifier((h * mask.unsqueeze(-1)).reshape(1, -1))
    assert torch.allclose(masked, reference, atol=1e-6)


def test_snn_mean_uses_mask_denominator() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 4, 8)
    mask = torch.tensor([[True, True, False, False]])
    model = SNNClinic(input_dim=8, n_classes=4, clinic_num_tokens=4, pooling="mean")
    model.eval()
    with torch.no_grad():
        masked = model(x_clinic=x, clinic_mask=mask)
        h = model.encoder(x[:, :2, :])
        reference = model.classifier(h.mean(dim=1))
    assert torch.allclose(masked, reference, atol=1e-6)


def test_cox_masks_tokens() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 4, 8)
    mask = torch.tensor([[True, True, False, False]])
    model = CoxClinic(input_dim=8, clinic_num_tokens=4)
    model.eval()
    with torch.no_grad():
        masked = model(x_clinic=x, clinic_mask=mask)
        reference = model.risk_head((x * mask.unsqueeze(-1)).reshape(1, -1))
    assert torch.allclose(masked, reference, atol=1e-6)


def test_attention_excludes_masked_keys_and_queries() -> None:
    from models.layers.cross_attention import MMAttention

    torch.manual_seed(0)
    att = MMAttention(dim=8, num_pathways=2, heads=1)
    att.eval()
    x = torch.randn(1, 5, 8)
    mask = torch.tensor([[True, False, True, True, False]])
    with torch.no_grad():
        out, attn_pathways, _, _ = att(x, mask=mask, return_attn=True)
    probabilities = attn_pathways.softmax(dim=-1)
    assert float(probabilities[0, 1]) == 0.0
    assert float(out[0, 1].abs().sum()) == 0.0
    assert float(out[0, 4].abs().sum()) == 0.0


def test_survgc_attention_split_uses_clinic_prefix() -> None:
    model = SurvGC_F(clinic_embedding_dim=8, gene_embedding_dim=12, clinic_num_tokens=8,
                     gene_projection_dim=8, clinic_projection_dim=8, num_classes=4)
    assert model.cross_attender.num_pathways == model.num_clinic == 8


def test_fold_mapping_validation_rejects_missing_and_empty() -> None:
    from main import _validate_fold_mappings

    class Args:
        pass

    args = Args()
    args.field_idx_by_fold = '{"0": [1, 2]}'
    args.onehot_fields_by_fold = None
    with pytest.raises(ValueError, match="missing folds"):
        _validate_fold_mappings(args, [0, 1])
    args.field_idx_by_fold = '{"0": [], "1": [3]}'
    with pytest.raises(ValueError, match="empty"):
        _validate_fold_mappings(args, [0, 1])
    args.field_idx_by_fold = None
    args.onehot_fields_by_fold = '{"0": [], "1": ["a"]}'
    with pytest.raises(ValueError, match="empty"):
        _validate_fold_mappings(args, [0, 1])


def test_direct_main_legacy_bank_requires_flag_and_still_checks_fields(tmp_path) -> None:
    from datasets.dataset_survival import SurvivalDatasetFactory

    factory = object.__new__(SurvivalDatasetFactory)
    legacy_root = tmp_path / "legacy"
    legacy_root.mkdir()
    (legacy_root / "field_index.json").write_text(
        __import__("json").dumps({"fields": ["diagnoses[].residual_disease"]}),
        encoding="utf-8",
    )
    clinic_dir = legacy_root / "embeddings" / "pt"
    clinic_dir.mkdir(parents=True)

    class Args:
        pass

    args = Args()
    args.clinic_dir = str(clinic_dir)
    args.field_idx = None
    args.onehot_fields = None
    args.allow_management_fields = False
    args.legacy_bank = False
    with pytest.raises(ValueError, match="legacy_bank"):
        SurvivalDatasetFactory._validate_inventory_clinic_input(factory, args)
    args.legacy_bank = True
    # O fields remain rejected even in explicit legacy mode.
    with pytest.raises(ValueError):
        SurvivalDatasetFactory._validate_inventory_clinic_input(factory, args)

    args.clinic_dir = str(tmp_path / "missing" / "embeddings" / "pt")
    Path(args.clinic_dir).mkdir(parents=True)
    args.legacy_bank = False
    with pytest.raises(FileNotFoundError, match="legacy_bank"):
        SurvivalDatasetFactory._validate_inventory_clinic_input(factory, args)


def test_survgc_attention_receives_clinic_mask() -> None:
    torch.manual_seed(0)
    model = SurvGC_F(clinic_embedding_dim=8, gene_embedding_dim=12, clinic_num_tokens=4,
                     gene_projection_dim=8, clinic_projection_dim=8, num_classes=4)
    model.eval()
    gene = torch.randn(2, 4, 12)
    clinic = torch.randn(2, 4, 8)
    mask = torch.tensor([[True, True, False, False], [True, False, False, False]])
    with torch.no_grad():
        unmasked = model(x_omic=gene, x_clinic=clinic, return_attn=False)
        masked = model(x_omic=gene, x_clinic=clinic, clinic_mask=mask, return_attn=False)
    assert torch.isfinite(masked).all()
    assert not torch.allclose(unmasked, masked)
