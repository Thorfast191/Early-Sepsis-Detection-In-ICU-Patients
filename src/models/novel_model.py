"""Backwards-compatible export pointing to RIGOR-Sepsis (Phase 6 novel model)."""

from src.models.rigor_sepsis import fit_predict_rigor_sepsis
from src.models.rigor_sepsis import fit_predict_rigor_sepsis as fit_predict_novel

__all__ = ["fit_predict_rigor_sepsis", "fit_predict_novel"]
