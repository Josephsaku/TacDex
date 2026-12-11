import copy
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from tacdex.data import Normalizer, load_episode, read_manifest, validate_episode
from tacdex.losses import multipositive_alignment, multipositive_candidates, pretrain_loss
from tacdex.models import ModelConfig, TactSpace
from tacdex.multipositive import MultiPositiveDataset, PairingConfig, collate_multipositive, normalized_edge_weights
from tacdex.physics import PhysicsConfig, contact_targets, cross_physics_loss, weighted_anchor_mean
from tacdex.synthetic import generate
from tacdex.training import load_checkpoint, restore_encoder, save_checkpoint, to_device


def save_episode(path, episode):
    payload = dict(episode, metadata=np.asarray(json.dumps(episode["metadata"])))
    np.savez_compressed(path, **payload)


@pytest.fixture
def candidate_data(tmp_path):
    manifest = generate(tmp_path / "data", frames=14)
    rows = json.loads(manifest.read_text())["episodes"]
    for row in rows:
        path = manifest.parent / row["path"]
        e = load_episode(path)
        n = len(e["time_s"])
        indices = np.arange(n)[:, None] + np.arange(3)[None, :]
        valid = indices < n
        indices[~valid] = -1
        e.update(candidate_sim_index=indices.astype(np.int64), candidate_valid=valid,
                 candidate_distance=np.broadcast_to([.01, .02, .03], (n, 3)).copy(),
                 sim_bank_time_s=np.arange(n) * .01,
                 sim_bank_depth_m=e["sim_depth_m"].copy(), sim_bank_force_N=e["sim_force_N"].copy())
        save_episode(path, e)
    m = read_manifest(manifest)
    episodes = [load_episode(r["resolved_path"]) for r in m["episodes"] if r["split"] == "align_train"]
    norm = Normalizer.fit(episodes, simulation_bank=True)
    config = ModelConfig(history=3, sim_history=2, width=16, layers=1, heads=2,
                         latent=8, projection_head=True, physics_heads=True)
    ds = MultiPositiveDataset(m, "align_train", config, norm)
    return manifest, m, norm, config, ds


def test_rectangular_graph_deduplicates_shared_candidates_without_transitivity(candidate_data):
    ds = candidate_data[-1]
    a, b = ds[0], ds[1]
    batch = collate_multipositive([a, b])
    assert batch["physics_targets"]["real"]["centroid_valid"].dtype == torch.bool
    assert batch["real"].shape[0] == 2
    assert batch["sim"].shape[0] == 4  # {2,3,4}, {3,4,5}
    positive = torch.isfinite(batch["positive_log_weights"])
    assert positive.sum(1).tolist() == [3, 3]
    assert positive.sum(0).tolist() == [1, 2, 2, 1]
    assert not positive[0, -1] and not positive[1, 0]
    allowed, _ = multipositive_candidates(batch, "cpu")
    assert allowed[positive].all()
    # Overlapping real histories exclude ambiguous negatives without adding edges.
    assert not allowed[0, -1] and not allowed[1, 0]
    reverse = normalized_edge_weights(batch["positive_log_weights"].T)
    torch.testing.assert_close(reverse.sum(1), torch.ones(4))
    assert reverse[1, 1] > reverse[1, 0]  # source distances .01 versus .02


def test_sim_history_uses_original_bank_not_retrieved_real_timeline(candidate_data):
    _, _, norm, config, ds = candidate_data
    e = ds.episodes[0]
    e["candidate_sim_index"][2] = [9, 6, 11]
    item = ds[0]
    obs = item["sim_observations"][0]
    assert obs["sim_window_end_index"] == 9
    expected = norm.transform(e["sim_bank_depth_m"][8:10, :, None], "sim")
    np.testing.assert_allclose(obs["sim"], expected)
    np.testing.assert_allclose(item["real"], norm.transform(e["real_taxel_N"][:3], "real"))


def test_float64_replay_inputs_are_converted_to_model_dtype(candidate_data):
    ds = candidate_data[-1]
    for episode in ds.episodes:
        for key in ("real_taxel_N", "real_force_N", "sim_bank_depth_m", "sim_bank_force_N"):
            episode[key] = episode[key].astype(np.float64)
    batch = collate_multipositive([ds[0], ds[12]])
    for key in ("real", "real_force", "sim", "sim_force"):
        assert batch[key].dtype == torch.float32
    z, _ = TactSpace(candidate_data[3])(batch)
    assert torch.isfinite(z["real"]).all()


def test_distance_contact_gates_leave_self_reconstruction_available(candidate_data):
    ds = candidate_data[-1]
    ds.pairing = PairingConfig(distance_threshold=.005)
    batch = collate_multipositive([ds[0], ds[12]])
    assert not torch.isfinite(batch["positive_log_weights"]).any()
    model = TactSpace(candidate_data[3])
    z, decoded = model(batch)
    loss, metrics = pretrain_loss(batch, z, decoded, positive_mode="multipositive",
                                  cross_reconstruction=False, physics_weight=.2)
    assert metrics["alignment"] == metrics["physics"] == 0
    assert metrics["reconstruction"] > 0
    loss.backward()
    assert model.encoders["real"].value.weight.grad.abs().sum() > 0
    ds.pairing = PairingConfig()
    ds.episodes[0]["sim_bank_depth_m"][:] = 0
    sample = ds[0]
    assert not sample["positive_edges"]  # real contact / sim background
    assert len(sample["sim_observations"]) == 1


def test_weighted_infonce_matches_manual_both_directions_and_single_pair_limit():
    torch.manual_seed(9)
    real, sim = torch.randn(3, 5, requires_grad=True), torch.randn(4, 5, requires_grad=True)
    logs = torch.tensor([[0., -1., -torch.inf, -torch.inf],
                         [-torch.inf, -.2, -.8, -torch.inf],
                         [-torch.inf, -torch.inf, -torch.inf, 0.]])
    allowed = torch.ones(3, 4, dtype=torch.bool)
    actual, entropy = multipositive_alignment(real, sim, logs, allowed, .2)
    scores = F.normalize(real, dim=-1) @ F.normalize(sim, dim=-1).T / .2
    wf, wr = normalized_edge_weights(logs), normalized_edge_weights(logs.T)
    expected = (-(wf * scores.log_softmax(1)).sum(1).mean()
                - (wr * scores.T.log_softmax(1)).sum(1).mean()) / 2
    torch.testing.assert_close(actual, expected)
    assert entropy > 0 and actual - entropy >= -1e-6
    actual.backward()
    assert torch.isfinite(real.grad).all() and torch.isfinite(sim.grad).all()
    diagonal = torch.full((3, 3), -torch.inf).fill_diagonal_(0)
    actual, entropy = multipositive_alignment(real, sim[:3], diagonal, torch.ones(3, 3, dtype=torch.bool), .2)
    scores = scores[:, :3]
    expected = (F.cross_entropy(scores, torch.arange(3)) + F.cross_entropy(scores.T, torch.arange(3))) / 2
    torch.testing.assert_close(actual, expected)
    assert entropy == 0


def test_no_positive_or_no_negative_has_finite_zero_gradients():
    r, s = torch.randn(2, 4, requires_grad=True), torch.randn(3, 4, requires_grad=True)
    logs = torch.full((2, 3), -torch.inf)
    loss, _ = multipositive_alignment(r, s, logs, torch.zeros(2, 3, dtype=torch.bool))
    assert loss == 0
    loss.backward()
    assert r.grad.abs().sum() == s.grad.abs().sum() == 0
    all_positive = torch.zeros(2, 3)
    loss, _ = multipositive_alignment(r, s, all_positive, torch.ones(2, 3, dtype=torch.bool))
    assert loss == 0


def test_known_unselected_candidates_and_identical_inputs_are_not_negatives(candidate_data):
    ds = candidate_data[-1]
    ds.pairing = PairingConfig(top_k=1)
    batch = collate_multipositive([ds[0], ds[1], ds[12]])
    allowed, positive = multipositive_candidates(batch, "cpu", exclude_overlapping_windows=False)
    assert not allowed[0, 1]  # exported near neighbour excluded even at k=1
    assert allowed[0, 2]
    batch["sim"][2] = batch["sim"][0]
    batch["sim_force"][2] = batch["sim_force"][0]
    allowed, positive = multipositive_candidates(batch, "cpu", exclude_overlapping_windows=False)
    assert not allowed[0, 2] and not allowed[2, 0]
    assert allowed[positive].all()


def test_masked_mean_is_per_valid_anchor_and_handles_nan_masked_targets():
    errors = torch.tensor([[2., 4.], [float("nan"), float("nan")]], requires_grad=True)
    valid = torch.tensor([[True, True], [False, False]])
    result = weighted_anchor_mean(errors, torch.tensor([[1., 3.], [1., 1.]]), valid)
    assert result == 3.5
    result.backward()
    torch.testing.assert_close(errors.grad, torch.tensor([[.25, .75], [0., 0.]]))


def test_physics_masks_centroid_uses_target_domain_and_all_heads_receive_gradients(candidate_data):
    batch = collate_multipositive([candidate_data[-1][0], candidate_data[-1][12]])
    model = TactSpace(candidate_data[3])
    z, decoded = model(batch)
    cfg = dict(positive_mode="multipositive", cross_reconstruction=False, physics_weight=.2)
    total, metrics = pretrain_loss(batch, z, decoded, **cfg)
    torch.testing.assert_close(total, metrics["reconstruction"] + metrics["alignment"] + .2 * metrics["physics"])
    torch.testing.assert_close(metrics["physics"], (metrics["physics_contact"] + metrics["physics_centroid"]
                               + .5 * metrics["physics_activation"] + metrics["physics_force"]) / 3.5)
    assert "real_to_sim_taxels" not in metrics and "sim_to_real_taxels" not in metrics
    for source in ("real", "sim"):
        target = "sim" if source == "real" else "real"
        decoded[source]["physics"][target]["centroid"].retain_grad()
        decoded[source][target].retain_grad()
        decoded[source][source].retain_grad()
    total.backward()
    for domain in ("real", "sim"):
        other = "sim" if domain == "real" else "real"
        assert decoded[domain][other].grad is None
        assert decoded[domain][domain].grad.abs().sum() > 0
        assert model.encoders[domain].value.weight.grad.abs().sum() > 0
        assert model.physics_heads[domain][-1].weight.grad.abs().sum() > 0
        assert model.projections[domain][-1].weight.grad.abs().sum() > 0
    # With zero observation-derived contact masks, changing centroids has no effect.
    for targets in batch["physics_targets"].values():
        targets["centroid_valid"].zero_()
        targets["centroid"].fill_(1000)
    z, decoded = model(batch)
    _, metrics = pretrain_loss(batch, z, decoded, **cfg)
    assert metrics["physics_centroid"] == 0
    assert metrics["physics_contact"] > 0
    assert torch.isfinite(metrics["physics"])


def test_physics_weights_tolerance_and_no_target_gradients(candidate_data):
    batch = collate_multipositive([candidate_data[-1][0], candidate_data[-1][12]])
    model = TactSpace(candidate_data[3])
    _, decoded = model(batch)
    for target in batch["physics_targets"].values():
        target["centroid"].requires_grad_()
        target["force"].requires_grad_()
    weights = normalized_edge_weights(batch["positive_log_weights"])
    config = dict(contact_weight=0, centroid_weight=1, activation_weight=0, force_weight=0,
                  centroid_tolerance_m=100.)
    loss, _ = cross_physics_loss(batch, decoded, weights, config)
    assert loss == 0
    loss.backward()
    for target in batch["physics_targets"].values():
        assert target["centroid"].grad is None and target["force"].grad is None


def test_descriptor_geometry_invalid_taxels_and_sdk_force_convention():
    geometry = np.array([[0, 0, 0, 1, 0, 0], [.02, 0, 0, 1, 0, 0], [100, 0, 0, 1, 0, 0]])
    values = np.array([[0., 0, 1], [0, 0, 3], [np.nan, np.nan, np.nan]])
    target = contact_targets(values, np.array([0., 0, 4]), geometry, np.array([True, True, False]),
                             "real", {"force_frame": "sdk_compression_positive"}, [1, 1, 2], PhysicsConfig())
    assert target["centroid_valid"]
    np.testing.assert_allclose(target["centroid"], [.015, 0, 0])
    np.testing.assert_allclose(target["force"], [0, 0, 2])
    assert target["activation"] == pytest.approx(1.)


@pytest.mark.parametrize("corruption", ["out_of_bounds", "duplicate", "nan_distance", "bank_force", "partial"])
def test_invalid_candidate_banks_rejected(candidate_data, corruption):
    e = copy.deepcopy(candidate_data[-1].episodes[0])
    if corruption == "out_of_bounds": e["candidate_sim_index"][0, 0] = 999
    elif corruption == "duplicate": e["candidate_sim_index"][0, 1] = e["candidate_sim_index"][0, 0]
    elif corruption == "nan_distance": e["candidate_distance"][0, 1] = np.nan
    elif corruption == "bank_force": e["sim_bank_force_N"][0, 0] = np.nan
    else: del e["sim_bank_time_s"]
    with pytest.raises(ValueError): validate_episode(e, paired=True)


def test_candidate_source_leakage_rejected(candidate_data):
    manifest = candidate_data[0]
    rows = json.loads(manifest.read_text())["episodes"]
    for split in ("align_train", "align_val"):
        row = next(row for row in rows if row["split"] == split)
        path = manifest.parent / row["path"]
        e = load_episode(path)
        e["metadata"]["state_pairing_source_sha256"] = {"simulation": "same-source"}
        save_episode(path, e)
    with pytest.raises(ValueError, match="Simulation candidate source leakage"):
        read_manifest(manifest)


@pytest.mark.parametrize("settings", [dict(contact_weight=-1), dict(force_weight=float("nan")),
                                      dict(centroid_scale_m=0), dict(real_taxel_softness_N=0)])
def test_invalid_physics_configuration_rejected(settings):
    with pytest.raises(ValueError): PhysicsConfig(**settings)


def test_checkpoint_restores_rectangular_model_and_loss_config(candidate_data, tmp_path):
    _, _, norm, mc, ds = candidate_data
    config = json.loads((Path(__file__).parents[1] / "configs/multi_pretrain.json").read_text())
    config["model"] = asdict(mc)
    original = TactSpace(mc).eval()
    path = tmp_path / "untrained.pt"
    save_checkpoint(path, schema_version=2, model_config=asdict(mc),
                    model=original.state_dict(), normalization=norm.stats, config=config)
    ckpt = load_checkpoint(path)
    assert ckpt["config"]["pairing"]["top_k"] == 3
    assert ckpt["config"]["loss"]["physics_weight"] == .2
    restored = restore_encoder(ckpt, "cpu").eval()
    batch = to_device(collate_multipositive([ds[0], ds[12]]), "cpu")
    with torch.no_grad():
        z, decoded = restored(batch)
        expected, _ = original(batch)
    torch.testing.assert_close(z["real"], expected["real"])
    torch.testing.assert_close(z["sim"], expected["sim"])
    assert len(z["sim"]) > len(z["real"])
    assert torch.isfinite(pretrain_loss(batch, z, decoded, **config["loss"])[0])


def test_importer_groups_flat_ranks_preserves_packets_and_original_bank(candidate_data, tmp_path):
    spec = importlib.util.spec_from_file_location("state_importer", Path(__file__).parents[1] / "scripts/import_state_pseudopairs.py")
    importer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(importer)
    old = copy.deepcopy(candidate_data[-1].episodes[0])
    n = len(old["time_s"])
    old["metadata"].update(force_frame="sdk_compression_positive", force_convention="sdk_compression_positive_v1",
                           taxel_order="identity", taxel_order_basis="user_confirmed", session_id="test_session")
    old.update(recorded_frame_index=np.arange(n), source_stamp_ns=np.arange(n), controller_phase=np.full(n, "hold"))
    old_path, pair_path, sim_path, out = [tmp_path / name for name in ("old.npz", "pairs.npz", "sim.npz", "new.npz")]
    save_episode(old_path, old)
    # Input may be rank-major; real history must still follow original packet order.
    rows = np.tile(np.arange(n), 3)
    ranks = np.repeat(np.arange(3), n)
    indices = (rows + ranks) % n
    np.savez_compressed(pair_path, real_packet_index=rows, real_list_index=rows, sim_index=indices,
                        distance=.01 * (ranks + 1), rank=ranks, real_taxel_N=old["real_taxel_N"][rows])
    raw = old["sim_force_N"].copy()
    raw[:, 2] *= -1
    np.savez_compressed(sim_path, time_s=np.arange(n) * .01, depth_m=old["sim_depth_m"],
                        force_sim_N=old["sim_force_N"], force_sim_raw_sensor_N=raw)
    report = importer.convert_episode(old_path, pair_path, sim_path, out, "align_train", "test", top_k=3)
    e = load_episode(out)
    assert report["candidate_count_mean"] == 3
    np.testing.assert_array_equal(e["real_taxel_N"], old["real_taxel_N"])
    np.testing.assert_array_equal(e["raw_event_id"], old["raw_event_id"])
    assert e["candidate_sim_index"].shape == (n, 3)
    np.testing.assert_allclose(e["sim_bank_time_s"], np.arange(n) * .01)
