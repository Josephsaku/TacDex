"""Symmetric InfoNCE and all four self/cross reconstruction paths."""
import torch
from torch.nn import functional as F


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
    geometry = batch["geometry"].to(values.device)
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


def masked_mse(pred, target, mask):
    valid = mask[:, None, :, None].expand_as(target)
    if not valid.any():
        raise ValueError("Reconstruction has no valid taxels")
    return (pred - target).square()[valid].mean()


def pretrain_loss(batch, embeddings, decoded, *, align_weight=1.0,
                  recon_weight=1.0, force_weight=1.0, temperature=0.1,
                  alignment="infonce", cross_reconstruction=True,
                  positive_mode="stimulus", exclude_overlapping_windows=True,
                  exclude_background_pairs=True, exclude_identical_inputs=True):
    if positive_mode not in {"stimulus", "paired"}:
        raise ValueError("positive_mode must be stimulus or paired")
    mask, alignment_details = None, {}
    if alignment == "infonce" and positive_mode == "paired":
        mask, positive = paired_candidates(batch, embeddings["real"].device,
            exclude_overlapping_windows=exclude_overlapping_windows,
            exclude_background_pairs=exclude_background_pairs,
            exclude_identical_inputs=exclude_identical_inputs,
            use_module_force="sim_force" in decoded["sim"])
        negatives = mask & ~positive
        alignment_details = {"alignment_anchor_fraction": negatives.any(1).float().mean(),
                             "alignment_negative_count": negatives.sum(1).float().mean()}
    align = alignment_loss(embeddings["real"], embeddings["sim"],
                           batch["pair_id"] if positive_mode == "paired" else batch["stimulus_id"],
                           temperature, alignment, candidate_mask=mask)
    if min(align_weight, recon_weight, force_weight) < 0:
        raise ValueError("Loss weights must be nonnegative")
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
    total = align_weight * align + recon_weight * reconstruction
    return total, {"total": total, "alignment": align, "reconstruction": reconstruction,
                   **alignment_details, **terms, **details}
