"""Explicit real-window -> original simulation-window candidate graphs."""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.utils.data import default_collate

from .data import EpisodeDataset, load_episode, validate_episode
from .physics import PhysicsConfig, contact_targets


@dataclass(frozen=True)
class PairingConfig:
    top_k: int = 3
    distance_threshold: float = 0.25
    distance_sigma: float = 0.05
    require_contact_match: bool = True

    def __post_init__(self):
        if not isinstance(self.top_k, int) or isinstance(self.top_k, bool) or self.top_k < 1:
            raise ValueError("Pairing top_k must be a positive integer")
        if not all(math.isfinite(v) and v > 0 for v in (self.distance_threshold, self.distance_sigma)):
            raise ValueError("Pairing distance threshold and sigma must be finite and positive")


class MultiPositiveDataset(EpisodeDataset):
    """Real histories follow packet time; sim histories follow native replay time.

    The rank-0 stream is kept in the episode for legacy probes only. It is never
    used to assemble simulation histories for this training mode.
    """
    def __init__(self, manifest, split, model_config, normalizer, *, pairing=None,
                 physics=None, max_history_gap_s=0.25):
        self.config, self.normalizer = model_config, normalizer
        self.paired, self.task = True, "depth"
        self.episodes = [load_episode(row["resolved_path"]) for row in manifest["episodes"] if row["split"] == split]
        if not self.episodes:
            raise ValueError(f"No episodes for {split}")
        self.pairing = PairingConfig(**(pairing or {}))
        self.physics = PhysicsConfig(**(physics or {}))
        self.bank_valid = []
        self.index = []
        for ei, episode in enumerate(self.episodes):
            validate_episode(episode, paired=True)
            if episode["sim_depth_m"].shape[1] != model_config.taxels or episode["real_taxel_N"].shape[-1] != model_config.real_channels:
                raise ValueError("Configured taxel/channel dimensions differ from observations")
            if "candidate_sim_index" not in episode:
                raise ValueError("multipositive requires candidate banks; re-import state pseudo-pairs with --top-k 3")
            capacity = episode["candidate_sim_index"].shape[1]
            if capacity < self.pairing.top_k:
                raise ValueError("Requested top_k exceeds exported candidate capacity; re-import more ranks")
            times = episode["sim_bank_time_s"]
            valid = np.zeros(len(times), dtype=bool)
            for end in range(model_config.sim_history - 1, len(times)):
                valid[end] = np.all(np.diff(times[end - model_config.sim_history + 1:end + 1]) <= max_history_gap_s)
            self.bank_valid.append(valid)
            h = model_config.history
            for end in range(h - 1, len(episode["time_s"])):
                start = end - h + 1
                broken = ("history_break_before" in episode and episode["history_break_before"][start + 1:end + 1].any())
                candidate_ids = episode["candidate_sim_index"][end][episode["candidate_valid"][end]]
                if (not broken and episode["frame_valid"][start:end + 1].all()
                        and np.all(np.diff(episode["time_s"][start:end + 1]) <= max_history_gap_s)
                        and valid[candidate_ids].any()):
                    self.index.append((ei, end))
        if not self.index:
            raise ValueError("No complete real/native-simulation history windows")

    def __getitem__(self, index):
        ei, end = self.index[index]
        e, c = self.episodes[ei], self.config
        real_slice = slice(end - c.history + 1, end + 1)
        geometry = e["geometry"].astype(np.float32).copy()
        geometry[:, :3] /= .01
        real = e["real_taxel_N"][real_slice].copy()
        real[:, ~e["real_mask"]] = 0
        real_targets = contact_targets(e["real_taxel_N"][end], e["real_force_N"][end],
                                      e["geometry"], e["real_mask"], "real", e["metadata"],
                                      self.normalizer.stats["real_force"], self.physics)
        name = e["metadata"]["episode_id"]
        item = dict(real=self.normalizer.transform(real, "real").astype(np.float32),
                    real_force=self.normalizer.transform(e["real_force_N"][real_slice], "real_force").astype(np.float32),
                    real_mask=e["real_mask"], geometry=geometry,
                    episode_id=name, pair_id=f"{name}:{int(e['raw_event_id'][end])}",
                    window_start_index=end - c.history + 1, window_end_index=end,
                    real_physics_targets=real_targets)
        exported = e["candidate_valid"][end]
        indices = e["candidate_sim_index"][end][exported]
        distances = e["candidate_distance"][end][exported]
        order = np.argsort(distances, kind="stable")
        observations, edges = [], {}
        for offset in order:
            sim_end, distance = int(indices[offset]), float(distances[offset])
            if not self.bank_valid[ei][sim_end]:
                continue
            sim_slice = slice(sim_end - c.sim_history + 1, sim_end + 1)
            sim = e["sim_bank_depth_m"][sim_slice, :, None].copy()
            sim[:, ~e["sim_mask"]] = 0
            target = contact_targets(e["sim_bank_depth_m"][sim_end], e["sim_bank_force_N"][sim_end],
                                     e["geometry"], e["sim_mask"], "sim", e["metadata"],
                                     self.normalizer.stats["sim_force"], self.physics)
            sim_id = f"{name}:sim:{sim_end}"
            obs = dict(sim=self.normalizer.transform(sim, "sim").astype(np.float32),
                       sim_force=self.normalizer.transform(e["sim_bank_force_N"][sim_slice], "sim_force").astype(np.float32),
                       sim_mask=e["sim_mask"], sim_geometry=geometry, sim_id=sim_id,
                       sim_episode_id=name, sim_window_start_index=sim_end - c.sim_history + 1,
                       sim_window_end_index=sim_end, sim_physics_targets=target)
            compatible = not self.pairing.require_contact_match or target["contact"] == real_targets["contact"]
            if distance <= self.pairing.distance_threshold and compatible and len(edges) < self.pairing.top_k:
                edges[sim_id] = distance
                observations.append(obs)
            elif not observations:
                # Keep a native sim observation for self reconstruction even if
                # no cross-domain edge is trustworthy. It gets no positive edge.
                observations.append(obs)
        # Drop a fallback once actual positives exist, unless it is itself positive.
        if edges:
            observations = [obs for obs in observations if obs["sim_id"] in edges]
        item["sim_observations"] = observations
        item["positive_edges"] = edges
        item["known_candidate_ids"] = [f"{name}:sim:{int(j)}" for j in indices]
        item["distance_sigma"] = self.pairing.distance_sigma
        return item


def collate_multipositive(items):
    """Deduplicate sim windows and preserve a rectangular, non-transitive graph."""
    pool = {}
    for item in items:
        for obs in item["sim_observations"]:
            pool.setdefault(obs["sim_id"], obs)
    skip = {"sim_observations", "positive_edges", "known_candidate_ids", "distance_sigma"}
    batch = default_collate([{key: value for key, value in item.items() if key not in skip} for item in items])
    batch.update(default_collate(list(pool.values())))
    batch["physics_targets"] = {"real": batch.pop("real_physics_targets"), "sim": batch.pop("sim_physics_targets")}
    lookup = {name: j for j, name in enumerate(pool)}
    log_weights = torch.full((len(items), len(pool)), -torch.inf)
    known = torch.zeros_like(log_weights, dtype=torch.bool)
    for i, item in enumerate(items):
        for name in item["known_candidate_ids"]:
            if name in lookup:
                known[i, lookup[name]] = True
        for name, distance in item["positive_edges"].items():
            log_weights[i, lookup[name]] = -0.5 * (distance / item["distance_sigma"]) ** 2
    batch["positive_log_weights"] = log_weights
    batch["known_candidate_mask"] = known
    return batch


def normalized_edge_weights(log_weights):
    """Stable per-anchor weights, including rows without a positive."""
    valid = torch.isfinite(log_weights)
    has_positive = valid.any(1)
    safe = torch.where(has_positive[:, None], log_weights, torch.zeros_like(log_weights))
    return safe.softmax(1).masked_fill(~valid, 0)
