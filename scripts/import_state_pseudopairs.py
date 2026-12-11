"""Convert ranked state pseudo-pairs into auditable TacDex v2 candidate banks.

The state pairing script emits the real packet index and the selected 100 Hz
simulation row, while the TacDex trainer consumes one episode containing both
streams. This adapter retains the rank-0 stream for legacy probes, preserves
unique real packets, and stores candidate edges plus the native simulation
timeline for multi-positive training. It never invents missing neighbours.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tacdex.data import validate_episode


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_episode(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as source:
        e = {key: source[key] for key in source.files}
    e["metadata"] = json.loads(str(e["metadata"]))
    return e


def write_episode(path: Path, episode: dict) -> None:
    payload = {k: v for k, v in episode.items() if k != "metadata"}
    payload["metadata"] = np.asarray(json.dumps(episode["metadata"], ensure_ascii=False))
    np.savez_compressed(path, **payload)


def convert_episode(old_path: Path, pair_path: Path, simulation_path: Path,
                    output_path: Path, split: str, dataset_id: str, top_k: int = 3) -> dict:
    old = read_episode(old_path)
    if output_path.exists():
        raise FileExistsError("Use a new output path to preserve previous datasets")
    with np.load(pair_path, allow_pickle=False) as source:
        pairs = {key: source[key] for key in source.files}
    with np.load(simulation_path, allow_pickle=False) as source:
        simulation = {key: source[key] for key in source.files}

    required = {"real_packet_index", "real_list_index", "sim_index", "distance", "rank", "real_taxel_N"}
    missing = required - set(pairs)
    if missing:
        raise ValueError(f"{pair_path}: missing pseudo-pair fields {sorted(missing)}")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    count = len(pairs["sim_index"])
    if not count or any(len(pairs[key]) != count for key in required):
        raise ValueError("Pseudo-pair fields must have equal, nonzero lengths")
    for key in ("real_packet_index", "real_list_index", "sim_index", "rank"):
        if pairs[key].ndim != 1 or pairs[key].dtype.kind not in "iu" or (pairs[key] < 0).any():
            raise ValueError(f"{key} must be a nonnegative integer vector")
    if pairs["distance"].shape != (count,) or not np.isfinite(pairs["distance"]).all() or (pairs["distance"] < 0).any():
        raise ValueError("Pair distances must be finite and nonnegative")

    # The pairer stores both the original frames.jsonl index and its compact
    # valid-packet index.  TacDex's recorded_frame_index is the former.
    row_by_packet = {int(packet): i for i, packet in enumerate(old["recorded_frame_index"])}
    try:
        rows = np.asarray([row_by_packet[int(packet)] for packet in pairs["real_packet_index"]], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"{pair_path}: pseudo-pair references an invalid real packet") from exc
    if not np.array_equal(pairs["real_taxel_N"], old["real_taxel_N"][rows]):
        raise ValueError(f"{pair_path}: real taxel stream differs from audited episode")

    all_sim_index = np.asarray(pairs["sim_index"], dtype=np.int64)
    if all_sim_index.max(initial=-1) >= len(simulation["time_s"]):
        raise ValueError(f"{pair_path}: simulation row out of range")
    for key in ("depth_m", "force_sim_N", "force_sim_raw_sensor_N"):
        if key not in simulation:
            raise ValueError(f"{simulation_path}: missing {key}")

    # Preserve one real observation per packet. Candidate edges are an adjacency
    # list, not repeated real frames and not an equivalence-class pair_id.
    candidate_index = np.full((len(old["time_s"]), top_k), -1, dtype=np.int64)
    candidate_distance = np.zeros(candidate_index.shape, dtype=np.float64)
    primary = []
    for row in range(len(old["time_s"])):
        selected = np.flatnonzero(rows == row)
        ranks = pairs["rank"][selected]
        if len(np.unique(ranks)) != len(ranks) or np.sum(ranks == 0) != 1:
            raise ValueError("Every real packet needs one rank-0 row and unique ranks")
        primary.append(selected[np.argmin(ranks)])
        selected = selected[np.argsort(pairs["distance"][selected], kind="stable")]
        unique, seen = [], set()
        for edge in selected:
            index = int(all_sim_index[edge])
            if index not in seen:
                unique.append(edge)
                seen.add(index)
        selected = np.asarray(unique[:top_k], dtype=np.int64)
        candidate_index[row, :len(selected)] = all_sim_index[selected]
        candidate_distance[row, :len(selected)] = pairs["distance"][selected]
    primary = np.asarray(primary, dtype=np.int64)
    sim_index = all_sim_index[primary]

    time_s = old["time_s"].copy()
    history_break = np.r_[True, (np.diff(time_s) > .25) |
                          (np.diff(old["recorded_frame_index"]) != 1)]
    metadata = dict(old["metadata"])
    metadata.update(
        dataset_id=dataset_id,
        split=split,
        pairing_verified=False,
        numerical_pairing_verified=True,
        pairing_method="state_pseudopair_current_previous_joint_pose",
        pair_error_definition="not applicable: simulation row selected by current and previous joint pose",
        state_pair_distance_threshold=max(float(np.max(pairs["distance"])), 1e-12),
        state_pairing_source_sha256={"pseudopairs": digest(pair_path), "simulation": digest(simulation_path)},
        physical_pairing_status="state_pseudopair_in_sample_replay",
        alignment_evaluation="in-sample",
        independent_test_eligible=False,
        max_contact_mismatch_fraction=.1,
        recommended_alignment="infonce",
        recommended_positive_mode="multipositive",
        state_candidate_top_k=top_k,
        state_candidate_scope="same_episode_replay",
    )
    episode = dict(
        time_s=time_s,
        sim_depth_m=np.asarray(simulation["depth_m"])[sim_index],
        sim_force_N=np.asarray(simulation["force_sim_N"])[sim_index],
        sim_force_raw_sensor_N=np.asarray(simulation["force_sim_raw_sensor_N"])[sim_index],
        real_taxel_N=old["real_taxel_N"].copy(),
        real_force_N=old["real_force_N"].copy(),
        geometry=old["geometry"].copy(),
        real_mask=old["real_mask"].copy(),
        sim_mask=old["sim_mask"].copy(),
        raw_event_id=old["raw_event_id"].copy(),
        source_stamp_ns=old["source_stamp_ns"].copy(),
        recorded_frame_index=old["recorded_frame_index"].copy(),
        controller_phase=old["controller_phase"].copy(),
        frame_valid=old["frame_valid"].copy(),
        history_break_before=history_break,
        pair_error_s=np.zeros(len(time_s), dtype=np.float64),
        pair_sim_index=sim_index,
        pair_distance=np.asarray(pairs["distance"], dtype=np.float64)[primary],
        pair_rank=np.asarray(pairs["rank"], dtype=np.int64)[primary],
        candidate_sim_index=candidate_index,
        candidate_distance=candidate_distance,
        candidate_valid=candidate_index >= 0,
        sim_bank_time_s=np.asarray(simulation["time_s"], dtype=np.float64),
        sim_bank_depth_m=np.asarray(simulation["depth_m"]),
        sim_bank_force_N=np.asarray(simulation["force_sim_N"]),
        sim_bank_force_raw_sensor_N=np.asarray(simulation["force_sim_raw_sensor_N"]),
        stimulus_id=old["stimulus_id"].copy(),
        contact_state=np.where(
            np.linalg.norm(old["real_force_N"], axis=1) > .1,
            np.where(np.max(np.asarray(simulation["depth_m"])[sim_index], axis=1) > 1e-6,
                     "both_contact", "real_only"),
            np.where(np.max(np.asarray(simulation["depth_m"])[sim_index], axis=1) > 1e-6,
                     "sim_only", "both_background")),
        metadata=metadata,
    )
    # Keep audited quality flags when present; they still describe the real
    # recording and the replay numerical QA, independent of the join rule.
    for key in ("original_joint_limit_exceeded", "index_idle_limit_exception",
                "numerical_qa_pass", "force_rmse_improved"):
        if key in old:
            episode[key] = old[key].copy()
    validate_episode(episode, paired=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_episode(output_path, episode)
    return {
        "path": str(output_path), "split": split,
        "session_id": metadata["session_id"], "episode_id": metadata["episode_id"],
        "frames": len(time_s), "sim_rows": int(len(np.unique(sim_index))),
        "distance_max": float(np.max(pairs["distance"])),
        "distance_median": float(np.median(pairs["distance"])),
        "candidate_top_k": top_k,
        "candidate_count_mean": float((candidate_index >= 0).sum(1).mean()),
        "contact_mismatch_fraction": float(np.mean(episode["contact_state"] == "real_only") +
                                             np.mean(episode["contact_state"] == "sim_only")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pseudopairs-root", type=Path, required=True)
    parser.add_argument("--simulation-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset-id", default="id3_statepairs_multi_v2")
    parser.add_argument("--top-k", type=int, default=3,
                        help="Maximum saved candidates per real packet; upstream must export multiple ranks")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new output directory to preserve previous datasets")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    old_manifest_dir = args.manifest.parent
    out_manifest = {"schema_version": 2, "dataset_id": args.dataset_id,
                    "pairing": "state_pseudopair_current_previous_joint_pose",
                    "source_manifest": str(args.manifest.resolve()), "episodes": []}
    reports = []
    for row in manifest["episodes"]:
        old_path = (old_manifest_dir / row["path"]).resolve()
        old = read_episode(old_path)
        meta = old["metadata"]
        session, episode = meta["session_id"], meta["episode_id"].split("/")[-1]
        pair_path = args.pseudopairs_root / session / f"{episode}.npz"
        sim_path = args.simulation_root / session / "replay" / episode / "final" / "simulation.npz"
        rel = Path("episodes") / session / f"{episode}.npz"
        report = convert_episode(old_path, pair_path, sim_path, args.out / rel,
                                 row["split"], args.dataset_id, args.top_k)
        out_manifest["episodes"].append({"path": str(rel), "split": row["split"]})
        reports.append(report)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(json.dumps(out_manifest, ensure_ascii=False, indent=2) + "\n")
    (args.out / "conversion_report.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"dataset_id": args.dataset_id, "episodes": len(reports),
                      "frames": sum(r["frames"] for r in reports)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
