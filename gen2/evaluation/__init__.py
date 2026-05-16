"""
Evaluation and Goodness-of-Fit metrics.

Modules:
    gof_metrics – FAS GOF and PGA GOF (Anderson 2004-style scoring)
    metrics     – Per-sample evaluation metrics (MSE, MAE, PGA error, envelope correlation)
"""

from gen2.evaluation.gof_metrics import evaluate_gof, gof_fas, gof_pga, gof_pga_batch
from gen2.evaluation.metrics import compute_metrics
