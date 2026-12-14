"""Goldstein-2026-style screening baseline: classic Cox stepwise + RF importance.

Only the screening stage (fixed set after one full-cohort pass) is implemented
here; the downstream 5-fold evaluation reuses the existing Clinic_Analyzer
entry points.
"""

from .tau import TAU_MONTHS, tau_months_for

__all__ = ["TAU_MONTHS", "tau_months_for"]
