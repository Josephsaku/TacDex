"""Observed contact descriptors and robust, masked multi-positive supervision.

Targets are domain-specific proxies, not an assertion that depth and force
centroids are identical. Thresholds are in SI units and never fitted on validation.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class PhysicsConfig:
    contact_weight: float = 1.0
    centroid_weight: float = 1.0
    activation_weight: float = 0.5
    force_weight: float = 1.0
    centroid_scale_m: float = 0.01
    centroid_tolerance_m: float = 0.0
    activation_scale: float = 1.0
    huber_beta: float = 1.0
    real_contact_force_N: float = 0.1
    sim_contact_depth_m: float = 1e-6
    real_taxel_threshold_N: float = 0.01
    real_taxel_softness_N: float = 0.002
    sim_taxel_threshold_m: float = 1e-6
    sim_taxel_softness_m: float = 2e-7
    real_normal_mode: str = "auto"
    real_normal_sign: float = 1.0

    def __post_init__(self):
        weights = [self.contact_weight, self.centroid_weight,
                   self.activation_weight, self.force_weight]
        numeric = [v for v in vars(self).values() if isinstance(v, (int, float))]
        if not all(math.isfinite(v) for v in numeric):
            raise ValueError("Physics settings must be finite")
        if min(weights) < 0 or sum(weights) <= 0:
            raise ValueError("Physics weights must be nonnegative with a positive sum")
        if min(self.centroid_scale_m, self.activation_scale, self.huber_beta,
               self.real_taxel_softness_N, self.sim_taxel_softness_m) <= 0:
            raise ValueError("Physics scales, softness and Huber beta must be positive")
        if min(self.centroid_tolerance_m, self.real_contact_force_N,
               self.sim_contact_depth_m, self.real_taxel_threshold_N,
               self.sim_taxel_threshold_m) < 0:
            raise ValueError("Physics thresholds and centroid tolerance must be nonnegative")
        if self.real_normal_mode not in {"auto", "sensor_normal", "compression_z"}:
            raise ValueError("Unknown real_normal_mode")
        if self.real_normal_sign not in {-1.0, 1.0}:
            raise ValueError("real_normal_sign must be -1 or +1")


def contact_targets(values, force, geometry, mask, domain, metadata, force_scale, cfg):
    """One observed frame -> targets; geometry is unscaled xyz(m), normals.

    SDK compression-positive taxels use their local compression channel. Taking
    a dot product of those features with curved sensor normals would be invalid.
    Other calibrated sensor-local forces are projected onto the taxel normals.
    """
    values = np.asarray(values, dtype=np.float64)
    force = np.asarray(force, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if domain == "sim":
        magnitude = np.maximum(values.reshape(-1), 0)
        contact = bool(magnitude[mask].max() > cfg.sim_contact_depth_m)
        threshold, softness = cfg.sim_taxel_threshold_m, cfg.sim_taxel_softness_m
    else:
        mode = cfg.real_normal_mode
        if mode == "auto":
            mode = "compression_z" if metadata["force_frame"] == "sdk_compression_positive" else "sensor_normal"
        normal = values[:, 2] if mode == "compression_z" else (values * geometry[:, 3:]).sum(-1)
        magnitude = np.maximum(cfg.real_normal_sign * normal, 0)
        contact = bool(np.linalg.norm(force) > cfg.real_contact_force_N)
        threshold, softness = cfg.real_taxel_threshold_N, cfg.real_taxel_softness_N
    magnitude = np.where(mask, magnitude, 0)
    mass = magnitude.sum()
    valid_centroid = contact and mass > 0
    centroid = (magnitude[:, None] * geometry[:, :3]).sum(0) / mass if valid_centroid else np.zeros(3)
    soft = 1 / (1 + np.exp(-np.clip((magnitude[mask] - threshold) / softness, -60, 60)))
    scale = np.asarray(force_scale, dtype=np.float64)
    return {"contact": np.float32(contact), "centroid": centroid.astype(np.float32),
            "centroid_valid": np.bool_(valid_centroid), "activation": np.float32(soft.mean()),
            "force": (force / scale).astype(np.float32), "force_scale": scale.astype(np.float32)}


def weighted_anchor_mean(errors, weights, valid):
    """Normalize over valid targets per anchor, then average valid anchors.

    A completely masked term is a differentiable zero. Multiplication alone
    cannot mask NaNs, so torch.where is also used for unavailable errors.
    """
    weights = weights.detach() * valid.to(weights.dtype)
    mass = weights.sum(1)
    eligible = mass > 0
    per_anchor = (weights * torch.where(valid, errors, 0)).sum(1) / mass.clamp_min(torch.finfo(weights.dtype).tiny)
    return per_anchor[eligible].mean() if eligible.any() else errors.nan_to_num().sum() * 0


def cross_physics_loss(batch, decoded, edge_weights, config=None, *, reverse_weights=None):
    cfg = PhysicsConfig(**(config or {}))
    terms, metrics = {}, {}
    targets = batch["physics_targets"]
    coefficients = {"contact": cfg.contact_weight, "centroid": cfg.centroid_weight,
                    "activation": cfg.activation_weight, "force": cfg.force_weight}
    reverse_weights = edge_weights.T if reverse_weights is None else reverse_weights
    for source, target, edges in (("real", "sim", edge_weights),
                                  ("sim", "real", reverse_weights)):
        pred = decoded[source]["physics"][target]
        # These labels must never receive gradients or come from model predictions.
        dst = {key: value.detach() for key, value in targets[target].items()}
        src = targets[source]
        all_valid = torch.ones_like(edges, dtype=torch.bool)
        centroid_valid = (src["centroid_valid"][:, None] & dst["centroid_valid"][None, :])
        contact = F.binary_cross_entropy_with_logits(
            pred["contact"][:, None].expand_as(edges), dst["contact"][None, :].expand_as(edges), reduction="none")
        distance = torch.linalg.vector_norm(pred["centroid"][:, None] * cfg.centroid_scale_m - dst["centroid"][None, :], dim=-1)
        residual = (distance - cfg.centroid_tolerance_m).clamp_min(0) / cfg.centroid_scale_m
        centroid = F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction="none", beta=cfg.huber_beta)
        activation_error = pred["activation"][:, None] - dst["activation"][None, :]
        activation = F.smooth_l1_loss(activation_error / cfg.activation_scale,
                                     torch.zeros_like(activation_error), reduction="none", beta=cfg.huber_beta)
        force_error = pred["force"][:, None, :] - dst["force"][None, :, :]
        force = F.smooth_l1_loss(force_error, torch.zeros_like(force_error), reduction="none", beta=cfg.huber_beta).mean(-1)
        prefix = f"{source}_to_{target}"
        for name, errors in (("contact", contact), ("centroid", centroid), ("activation", activation), ("force", force)):
            valid = centroid_valid if name == "centroid" else all_valid
            value = weighted_anchor_mean(errors, edges, valid)
            metrics[f"{prefix}_{name}_loss"] = value
            terms.setdefault(name, []).append(value)
        metrics[f"{prefix}_centroid_mae_mm"] = weighted_anchor_mean(distance.detach() * 1000, edges, centroid_valid)
        metrics[f"{prefix}_activation_mae"] = weighted_anchor_mean(activation_error.detach().abs(), edges, all_valid)
        metrics[f"{prefix}_force_mae_N"] = weighted_anchor_mean(
            (force_error.detach().abs() * dst["force_scale"][None]).mean(-1), edges, all_valid)
        metrics[f"{prefix}_centroid_anchor_fraction"] = ((edges * centroid_valid).sum(1) > 0).float().mean()
    averaged = {name: torch.stack(values).mean() for name, values in terms.items()}
    total = sum(coefficients[name] * value for name, value in averaged.items()) / sum(coefficients.values())
    metrics.update({f"physics_{name}": value for name, value in averaged.items()})
    return total, metrics
