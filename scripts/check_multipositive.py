"""Audit candidate batches and loss forwards without training or saving weights."""
import argparse
import json
from pathlib import Path

import torch

from tacdex.data import Normalizer, load_episode, manifest_digest, read_manifest
from tacdex.losses import multipositive_candidates, pretrain_loss
from tacdex.models import ModelConfig, TactSpace
from tacdex.training import dataset, make_loader, seed_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", default="configs/multi_pretrain.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    cfg = json.loads(Path(args.config).read_text())
    if cfg["loss"]["positive_mode"] != "multipositive":
        raise ValueError("This checker requires positive_mode=multipositive")
    seed_all(cfg.get("seed", 7))
    torch.set_num_threads(2)
    manifest = read_manifest(args.manifest)
    episodes = [load_episode(r["resolved_path"]) for r in manifest["episodes"] if r["split"] == "align_train"]
    norm = Normalizer.fit(episodes, simulation_bank=True)
    mc = ModelConfig(**cfg["model"])
    model = TactSpace(mc).eval()
    reports = {}
    for split in ("align_train", "align_val"):
        ds = dataset(manifest, split, mc, norm, cfg, paired=True)
        loader = make_loader(ds, cfg, shuffle=False, contrastive=True)
        samples = positives = eligible = negatives = sim_observations = 0
        first = None
        for batch in loader:
            if first is None:
                first = batch
            allowed, positive = multipositive_candidates(batch, "cpu",
                exclude_overlapping_windows=cfg["loss"].get("exclude_overlapping_windows", True),
                exclude_background_pairs=cfg["loss"].get("exclude_background_pairs", True),
                exclude_identical_inputs=cfg["loss"].get("exclude_identical_inputs", True),
                use_module_force=mc.use_module_force)
            assert allowed[positive].all()
            assert positive.sum(1).max() <= ds.pairing.top_k
            assert len(set(batch["sim_id"])) == len(batch["sim"])
            negative = allowed & ~positive
            samples += len(batch["real"])
            sim_observations += len(batch["sim"])
            positives += int(positive.sum())
            eligible += int((positive.any(1) & negative.any(1)).sum())
            negatives += int(negative.sum())
        with torch.no_grad():
            z, decoded = model(first)
            loss, metrics = pretrain_loss(first, z, decoded, **cfg["loss"])
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite multi-positive loss")
        reports[split] = dict(real_windows=samples, batches=len(loader), sim_observations=sim_observations,
                              mean_positives=positives / samples, mean_negatives=negatives / samples,
                              eligible_anchor_fraction=eligible / samples,
                              forward_metrics={key: float(value) for key, value in metrics.items()})
    assert all(p.grad is None for p in model.parameters())
    report = dict(passed=True, training_started=False, weights_saved=False,
                  scope="All candidate batches audited; one random-model forward per split. Not training performance.",
                  manifest_sha256=manifest_digest(args.manifest), config=cfg, splits=reports)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
