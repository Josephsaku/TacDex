"""Legacy paired training and explicit multi-positive contact-physics training."""
import math
import torch
from torch.nn import functional as F

from .multipositive import normalized_edge_weights
from .physics import cross_physics_loss


def alignment_loss(real, sim, stimulus_ids, temperature=0.1, mode="infonce", candidate_mask=None):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if mode == "none":
        return (real.sum() + sim.sum()) * 0
    if mode == "mse":
        return F.mse_loss(real, sim)
    if mode != "infonce":
        raise ValueError(f"Unknown alignment: {mode}")
    if candidate_mask is None and len(set(stimulus_ids)) < 2:
        raise ValueError("InfoNCE needs at least two distinct physical stimuli")
    logits = F.normalize(real, dim=-1) @ F.normalize(sim, dim=-1).T / temperature
    positive = torch.tensor([[a == b for b in stimulus_ids] for a in stimulus_ids],
                            dtype=torch.bool, device=logits.device)
    candidates = torch.ones_like(positive) if candidate_mask is None else candidate_mask.to(real.device)
    if candidates.shape != positive.shape or candidates.dtype != torch.bool:
        raise ValueError("InfoNCE candidate mask must be boolean [B,B]")
    candidates = candidates | positive
    def direction(scores, targets, allowed):
        eligible = (allowed & ~targets).any(1)
        if not eligible.any():
            return scores.sum() * 0
        logp = scores.masked_fill(~allowed, -torch.inf).log_softmax(1)
        loss = -torch.where(targets, logp, 0).sum(1) / targets.sum(1)
        return loss[eligible].mean()
    return (direction(logits, positive, candidates) + direction(logits.T, positive.T, candidates.T)) / 2


@torch.no_grad()
def identical_encoder_inputs(batch, domain, *, use_module_force=True):
    """Exact observation equivalence, independent of learned embeddings or contact thresholds.

    Include the entire input history, valid taxel geometry and mask, plus the
    module force when enabled. Invalid taxels cannot influence the CLS output.
    Group rows rather than allocating a [B,B,history*taxels*channels] tensor.
    """
    values = batch[domain].detach()
    mask = batch[f"{domain}_mask"].to(values.device)
    geometry = batch.get(f"{domain}_geometry", batch["geometry"]).to(values.device)
    if geometry.ndim == 2:
        geometry = geometry.unsqueeze(0).expand(len(values), -1, -1)
    features = [values.masked_fill(~mask[:, None, :, None], 0).flatten(1),
                geometry.masked_fill(~mask[:, :, None], 0).flatten(1),
                mask.to(values.dtype)]
    if use_module_force:
        features.append(batch[f"{domain}_force"].detach().to(values.device).flatten(1))
    _, groups = torch.unique(torch.cat(features, dim=1), dim=0, return_inverse=True)
    return groups[:, None] == groups[None, :]


def paired_candidates(batch, device, *, exclude_overlapping_windows=True,
                      exclude_background_pairs=True, exclude_identical_inputs=True,
                      use_module_force=True):
    """Preserve recorded positives; mask negatives indistinguishable in either domain.

    The union of real/sim equivalence is symmetric, so neither InfoNCE direction
    asks an encoder to distinguish identical observations. No extra positives
    are created. Set exclude_identical_inputs=False only to replay the old rule.
    """
    ids = batch["pair_id"]
    positive = torch.tensor([[a == b for b in ids] for a in ids], dtype=torch.bool, device=device)
    allowed = torch.ones_like(positive)
    if exclude_overlapping_windows:
        episodes = batch["episode_id"]
        same_episode = torch.tensor([[a == b for b in episodes] for a in episodes], device=device)
        start = torch.as_tensor(batch["window_start_index"], device=device)
        end = torch.as_tensor(batch["window_end_index"], device=device)
        overlap = (start[:, None] <= end[None, :]) & (start[None, :] <= end[:, None])
        allowed &= ~(same_episode & overlap)
    if exclude_background_pairs:
        contact = torch.as_tensor(batch["contact_active"], device=device, dtype=torch.bool)
        allowed &= contact[:, None] | contact[None, :]
    if exclude_identical_inputs:
        for domain in ("real", "sim"):
            identical = identical_encoder_inputs(batch, domain, use_module_force=use_module_force)
            allowed &= ~identical.to(device)
    return allowed | positive, positive


def multipositive_candidates(batch, device, *, exclude_overlapping_windows=True,
                             exclude_background_pairs=True, exclude_identical_inputs=True,
                             use_module_force=True):
    """Mask ambiguous negatives without turning equivalences into extra positives."""
    positive = torch.isfinite(batch["positive_log_weights"].to(device))
    allowed = ~batch["known_candidate_mask"].to(device)
    if exclude_overlapping_windows:
        overlaps = {}
        for domain in ("real", "sim"):
            prefix = "" if domain == "real" else "sim_"
            names = batch[f"{prefix}episode_id"]
            same = torch.tensor([[a == b for b in names] for a in names], device=device)
            start = torch.as_tensor(batch[f"{prefix}window_start_index"], device=device)
            end = torch.as_tensor(batch[f"{prefix}window_end_index"], device=device)
            overlaps[domain] = same & (start[:, None] <= end[None, :]) & (start[None, :] <= end[:, None])
        allowed &= ~((overlaps["real"].float() @ positive.float()) > 0)
        allowed &= ~((positive.float() @ overlaps["sim"].float()) > 0)
    if exclude_background_pairs:
        contact = batch["physics_targets"]
        allowed &= (contact["real"]["contact"].to(device).bool()[:, None]
                    | contact["sim"]["contact"].to(device).bool()[None, :])
    if exclude_identical_inputs:
        real_same = identical_encoder_inputs(batch, "real", use_module_force=use_module_force).to(device)
        sim_same = identical_encoder_inputs(batch, "sim", use_module_force=use_module_force).to(device)
        allowed &= ~((real_same.float() @ positive.float()) > 0)
        allowed &= ~((positive.float() @ sim_same.float()) > 0)
    return allowed | positive, positive


def multipositive_alignment(real, sim, log_weights, candidates, temperature=0.1):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if log_weights.shape != (len(real), len(sim)) or candidates.shape != log_weights.shape or candidates.dtype != torch.bool:
        raise ValueError("Multi-positive matrices must have shape [B_real,B_sim]")
    if torch.isnan(log_weights).any() or torch.isposinf(log_weights).any():
        raise ValueError("Positive log weights must be finite or negative infinity")
    positive = torch.isfinite(log_weights)
    candidates = candidates | positive
    logits = F.normalize(real, dim=-1) @ F.normalize(sim, dim=-1).T / temperature

    def direction(scores, logs, allowed):
        pos = torch.isfinite(logs)
        eligible = pos.any(1) & (allowed & ~pos).any(1)
        weights = normalized_edge_weights(logs)
        if not eligible.any():
            return scores.sum() * 0, scores.sum() * 0
        scores = scores[eligible].masked_fill(~allowed[eligible], -torch.inf)
        logp = scores.log_softmax(1)
        w = weights[eligible]
        ce = -(w * torch.where(pos[eligible], logp, 0)).sum(1).mean()
        entropy = -(w * w.clamp_min(torch.finfo(w.dtype).tiny).log()).sum(1).mean()
        return ce, entropy

    forward, entropy_f = direction(logits, log_weights, candidates)
    reverse, entropy_r = direction(logits.T, log_weights.T, candidates.T)
    return (forward + reverse) / 2, (entropy_f + entropy_r) / 2


def masked_mse(pred, target, mask):
    valid = mask[:, None, :, None].expand_as(target)
    if not valid.any():
        raise ValueError("Reconstruction has no valid taxels")
    return (pred - target).square()[valid].mean()


def pretrain_loss(batch, embeddings, decoded, *, align_weight=1.0,
                  recon_weight=1.0, force_weight=1.0, temperature=0.1,
                  alignment="infonce", cross_reconstruction=True,
                  positive_mode="stimulus", exclude_overlapping_windows=True,
                  exclude_background_pairs=True, exclude_identical_inputs=True,
                  physics_weight=0.0, physics=None):
    if positive_mode not in {"stimulus", "paired", "multipositive"}:
        raise ValueError("positive_mode must be stimulus, paired or multipositive")
    if not all(math.isfinite(w) and w >= 0 for w in (align_weight, recon_weight, force_weight, physics_weight)):
        raise ValueError("Loss weights must be finite and nonnegative")
    if (physics_weight > 0 or positive_mode == "multipositive") and cross_reconstruction:
        raise ValueError("Contact-physics/multi-positive training requires cross_reconstruction=false")
    mask, alignment_details = None, {}
    if positive_mode == "multipositive":
        if alignment not in {"infonce", "none"}:
            raise ValueError("Multi-positive alignment supports infonce or none")
        log_weights = batch["positive_log_weights"].to(embeddings["real"].device)
        mask, positive = multipositive_candidates(batch, embeddings["real"].device,
            exclude_overlapping_windows=exclude_overlapping_windows,
            exclude_background_pairs=exclude_background_pairs,
            exclude_identical_inputs=exclude_identical_inputs,
            use_module_force="sim_force" in decoded["sim"])
        weights = normalized_edge_weights(log_weights)
        reverse_weights = normalized_edge_weights(log_weights.T)
        negatives = mask & ~positive
        if alignment == "infonce":
            align, entropy = multipositive_alignment(embeddings["real"], embeddings["sim"], log_weights, mask, temperature)
        else:
            align = (embeddings["real"].sum() + embeddings["sim"].sum()) * 0
            entropy = align
        has_positive = positive.any(1)
        cosine = embeddings["real"] @ embeddings["sim"].T
        paired_cosine = (weights * cosine).sum(1)[has_positive].mean() if has_positive.any() else cosine.sum() * 0
        alignment_details = {
            "alignment_anchor_fraction": (has_positive & negatives.any(1)).float().mean(),
            "alignment_reverse_anchor_fraction": (positive.any(0) & negatives.any(0)).float().mean(),
            "alignment_negative_count": negatives.sum(1).float().mean(),
            "alignment_positive_count": positive.sum(1).float().mean(),
            "alignment_positive_anchor_fraction": has_positive.float().mean(),
            "alignment_target_entropy": entropy,
            "alignment_minus_entropy": align - entropy,
            "paired_cosine": paired_cosine,
        }
    elif alignment == "infonce" and positive_mode == "paired":
        mask, positive = paired_candidates(batch, embeddings["real"].device,
            exclude_overlapping_windows=exclude_overlapping_windows,
            exclude_background_pairs=exclude_background_pairs,
            exclude_identical_inputs=exclude_identical_inputs,
            use_module_force="sim_force" in decoded["sim"])
        negatives = mask & ~positive
        alignment_details = {"alignment_anchor_fraction": negatives.any(1).float().mean(),
                             "alignment_negative_count": negatives.sum(1).float().mean()}
    if positive_mode != "multipositive":
        align = alignment_loss(embeddings["real"], embeddings["sim"],
                               batch["pair_id"] if positive_mode == "paired" else batch["stimulus_id"],
                               temperature, alignment, candidate_mask=mask)
    terms, details = {}, {}
    for source in ("real", "sim"):
        for target in ("real", "sim"):
            if source != target and not cross_reconstruction:
                continue
            value = masked_mse(decoded[source][target], batch[target], batch[f"{target}_mask"])
            details[f"{source}_to_{target}_taxels"] = value
            force_key = f"{target}_force"
            if force_key in decoded[source]:
                force_error = F.mse_loss(decoded[source][force_key], batch[force_key])
                details[f"{source}_to_{target}_force"] = force_error
                value = (value + force_weight * force_error) / (1 + force_weight)
            terms[f"{source}_to_{target}"] = value
    reconstruction = torch.stack(list(terms.values())).mean()
    physical = align * 0
    if physics_weight > 0:
        if positive_mode != "multipositive":
            raise ValueError("Physics loss requires multipositive targets and edge weights")
        physical, physics_details = cross_physics_loss(batch, decoded, weights, physics, reverse_weights=reverse_weights)
        details.update(physics_details)
    total = align_weight * align + recon_weight * reconstruction + physics_weight * physical
    return total, {"total": total, "alignment": align, "reconstruction": reconstruction,
                   "physics": physical,
                   **alignment_details, **terms, **details}
