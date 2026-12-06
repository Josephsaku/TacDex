"""Import ID3 session deliveries without rerunning simulation or changing taxel order.

The named SDK convention is a feature convention, not a calibrated vector frame.
Only numerical/temporal checks are certified here; physical assumptions remain
visible in metadata. ZIP contents are treated as data, never executed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

from .adapters import pair_nearest, read_geometry_csv

DEPTH_METHOD = "taxel_convex_cell_distance"
FORCE_CONVENTION = "sdk_compression_positive_v1"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")


def arrays(path):
    with np.load(path, allow_pickle=False) as source:
        return {k: source[k] for k in source.files}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_relative(name):
    path = PurePosixPath(name)
    require(bool(name) and not path.is_absolute() and ".." not in path.parts and
            "\\" not in name and ":" not in name, f"Unsafe relative path: {name}")
    return Path(*path.parts)


def extract_delivery(source, destination):
    with zipfile.ZipFile(source) as archive:
        seen = set()
        for entry in archive.infolist():
            rel = safe_relative(entry.filename)
            require(rel not in seen, f"Duplicate ZIP entry: {rel}")
            seen.add(rel)
            require((entry.external_attr >> 16) & 0o170000 != 0o120000, "ZIP symlinks unsupported")
            target = destination / rel
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    roots = list(destination.glob("*/SHA256SUMS"))
    require(len(roots) == 1, "Expected one delivery root containing SHA256SUMS")
    return roots[0].parent


def verify_delivery(root):
    checks = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        rel = safe_relative(name.lstrip("*"))
        require(str(rel) not in checks, f"Duplicate checksum entry: {rel}")
        require((root / rel).is_file() and digest(root / rel) == expected,
                f"Delivery checksum mismatch: {rel}")
        checks[str(rel)] = expected
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    require(actual - {"SHA256SUMS"} == set(checks), "Checksum list does not cover delivery files")
    return checks


def interpolation_trace(real_time, sim_time, tolerance_s=.02, max_span_s=.025):
    """Nearest-source error plus actual linear brackets; reject extrapolation."""
    r, s = np.asarray(real_time), np.asarray(sim_time)
    require(np.isfinite([tolerance_s, max_span_s]).all() and
            min(tolerance_s, max_span_s) > 0, "Invalid interpolation limits")
    require(s.ndim == 1 and len(s) >= 2, "At least two simulation samples required")
    nearest, delta, valid = pair_nearest(r, s, tolerance_s)
    right = np.clip(np.searchsorted(s, r, side="left"), 0, len(s) - 1)
    left = np.maximum(right - 1, 0)
    left = np.where(s[right] == r, right, left)
    span = s[right] - s[left]
    weight = np.divide(r - s[left], span, out=np.zeros_like(r, dtype=float), where=span > 0)
    valid &= (span <= max_span_s) & (weight >= 0) & (weight <= 1)
    return dict(sim_left_index=left, sim_right_index=right,
                sim_left_time_s=s[left], sim_right_time_s=s[right],
                sim_right_weight=weight, pair_error_s=delta,
                sim_nearest_index=nearest, temporal_valid=valid)


def interpolate(values, trace):
    w = trace["sim_right_weight"].reshape((-1,) + (1,) * (values.ndim - 1))
    a, b = values[trace["sim_left_index"]], values[trace["sim_right_index"]]
    return a + w * (b - a)


def numeric(value, shape, name):
    a = np.asarray(value)
    require(a.shape == shape and a.dtype.kind in "fiu" and np.isfinite(a).all(),
            f"{name} must be finite numeric {shape}")
    return a


def deduplicate_events(events, stamps, taxels, force):
    """Publisher IDs, not equal readings, identify duplicates."""
    seen, keep = {}, []
    require(events.dtype.kind in "iu" and (events >= 0).all(), "Invalid event IDs")
    for i, event in enumerate(events.tolist()):
        if event in seen:
            j = seen[event]
            require(stamps[i] == stamps[j] and np.array_equal(taxels[i], taxels[j]) and
                    np.array_equal(force[i], force[j]), "Conflicting duplicate tactile event")
        else:
            seen[event] = i
            keep.append(i)
    return np.asarray(keep, dtype=np.int64)


def window_ends(e, history=10, max_gap_s=.25):
    t, valid = e["time_s"], e["frame_valid"]
    breaks = e.get("history_break_before", np.zeros(len(t), dtype=bool))
    return np.array([i for i in range(history - 1, len(t))
                     if valid[i-history+1:i+1].all() and
                     not breaks[i-history+2:i+1].any() and
                     (np.diff(t[i-history+1:i+1]) <= max_gap_s).all()], dtype=np.int64)


def contact_metrics(e, selected=None):
    r, s = np.linalg.norm(e["real_force_N"], axis=1), np.linalg.norm(e["sim_force_N"], axis=1)
    choose = np.ones(len(r), dtype=bool) if selected is None else selected
    r, s, depth = r[choose], s[choose], e["sim_depth_m"][choose]
    real, sim = r > .1, depth.max(1) > 1e-6
    strong = r >= 1
    squared = (s-r)**2
    return dict(frames=len(r), contact_frames=int(real.sum()), strong_contact_frames=int(strong.sum()),
                both_contact_frames=int((real & sim).sum()), real_only_frames=int((real & ~sim).sum()),
                sim_only_frames=int((~real & sim).sum()),
                strong_depth_coverage=float((strong & sim).sum()/strong.sum()) if strong.any() else None,
                depth_coverage=float((real & sim).sum()/real.sum()) if real.any() else None,
                contact_fraction=float(real.mean()) if len(real) else None,
                contact_mismatch_fraction=float((real != sim).mean()) if len(real) else None,
                force_magnitude_rmse_N=float(np.sqrt(squared.mean())) if len(r) else None,
                contact_force_magnitude_rmse_N=float(np.sqrt(squared[real].mean())) if real.any() else None,
                strong_contact_force_magnitude_rmse_N=float(np.sqrt(squared[strong].mean())) if strong.any() else None,
                active_sim_taxels=np.flatnonzero((depth > 0).any(0)).tolist(),
                max_depth_um=float(depth.max()*1e6) if len(depth) else None)


def adapt_episode(folder, geometry, geometry_id, source_hashes, split="align_train"):
    from .data import validate_episode

    p, s = arrays(folder / "paired.npz"), arrays(folder / "simulation.npz")
    report = read_json(folder / "report.json")
    raw = folder / "recording"
    frames = [json.loads(line) for line in (raw / "frames.jsonl").read_text().splitlines() if line.strip()]
    original = read_json(raw / "metadata.json")
    require(report.get("complete") is True and report.get("method") == "hybrid" and
            report.get("query_cells_entered_solver") is False, "Expected complete hybrid replay")
    require(report.get("force_schema") == "id3_compression_positive_v1", "Unknown force convention")
    require(original.get("synthetic") is False, "Expected measured recording")
    for name, expected in report["input_sha256"].items():
        require(digest(raw / Path(name).name) == expected, f"Original source hash mismatch: {name}")
    require(digest(folder.parent.parent / "bias.json") == report["bias_sha256"], "Bias hash mismatch")
    t = p["time_s"]
    require(t.ndim == 1 and len(t) >= 2 and np.isfinite(t).all() and (np.diff(t) >= 0).all(),
            "Invalid paired clock")
    count, n = len(t), len(geometry)
    for key, shape in (("depth_m", (count, n)), ("taxel_real_sdk_N", (count, n, 3)),
                       ("force_real_sdk_N", (count, 3)), ("force_sim_N", (count, 3)),
                       ("force_sim_raw_sensor_N", (count, 3))):
        numeric(p[key], shape, key)
    require((p["depth_m"] >= 0).all(), "Negative depth")
    idx = p["recorded_frame_index"]
    require(idx.shape == t.shape and idx.dtype.kind in "iu" and (idx >= 0).all() and
            (idx < len(frames)).all() and (np.diff(idx) > 0).all(), "Invalid recording indices")
    require(np.array_equal(idx, np.flatnonzero([f["valid"] for f in frames])),
            "Paired rows do not match valid recorded frames")
    selected = [frames[i] for i in idx]
    require(all(f["id3"]["sensor_id"] == 3 and f["id3_resultant"]["sensor_id"] == 3 for f in selected),
            "Non-ID3 measurement")
    require(np.array_equal(p["taxel_real_sdk_N"], [f["id3"]["taxel_N"] for f in selected]) and
            np.array_equal(p["force_real_sdk_N"], [f["id3_resultant"]["force_N"] for f in selected]),
            "Paired real readings differ from recording")
    stamps = np.asarray([f["id3"]["source_stamp_ns"] for f in selected], dtype=np.int64)
    require(np.array_equal(stamps, p["source_stamp_ns"]) and
            np.array_equal(stamps, [f["source_stamp_ns"] for f in selected]), "Tactile clock mismatch")
    relative_time = np.asarray([(int(x)-int(frames[0]["source_stamp_ns"]))/1e9 for x in stamps])
    require(np.allclose(t, relative_time, rtol=0, atol=1e-12), "Time origin mismatch")
    events = np.asarray([f["id3"]["event_id"] for f in selected])
    keep = deduplicate_events(events, stamps, p["taxel_real_sdk_N"], p["force_real_sdk_N"])
    trace = interpolation_trace(t, s["time_s"])
    errors = {}
    for key in ("depth_m", "force_sim_raw_sensor_N"):
        numeric(s[key], (len(s["time_s"]),) + p[key].shape[1:], key)
        expected = interpolate(s[key], trace)
        errors[key] = float(np.abs(expected - p[key]).max())
        require(np.allclose(p[key], expected, atol=1e-12, rtol=1e-9), f"Interpolation mismatch: {key}")
    require((s["depth_m"] >= 0).all(), "Negative simulation depth")
    for stream in (p, s):
        expected = stream["force_sim_raw_sensor_N"].copy()
        expected[:, 2] = np.abs(expected[:, 2])
        require(np.array_equal(expected, stream["force_sim_N"]), "Compression-positive force mismatch")
    phases = np.asarray([f.get("controller_phase", "unknown") for f in selected])
    require(np.array_equal(phases, p["controller_phase"]), "Phase mismatch")
    e = dict(time_s=t[keep], sim_depth_m=p["depth_m"][keep], sim_force_N=p["force_sim_N"][keep],
             real_taxel_N=p["taxel_real_sdk_N"][keep], real_force_N=p["force_real_sdk_N"][keep],
             sim_force_raw_sensor_N=p["force_sim_raw_sensor_N"][keep], geometry=geometry.copy(),
             real_mask=np.ones(n, dtype=bool), sim_mask=np.ones(n, dtype=bool),
             raw_event_id=events[keep], source_stamp_ns=stamps[keep], recorded_frame_index=idx[keep],
             controller_phase=phases[keep])
    e.update({key: value[keep] for key, value in trace.items() if key != "temporal_valid"})
    e["force_detail_delta_s"] = np.array([(int(f["id3_resultant"]["source_stamp_ns"]) -
                                         int(f["id3"]["source_stamp_ns"]))/1e9 for f in selected])[keep]
    e["resultant_event_id"] = np.array([f["id3_resultant"]["event_id"] for f in selected])[keep]
    e["frame_valid"] = trace["temporal_valid"][keep] & (np.abs(e["force_detail_delta_s"]) <= .02)
    e["history_break_before"] = np.r_[True, (np.diff(e["time_s"]) > .25) |
                                      (np.diff(e["recorded_frame_index"]) != 1)]
    for key in ("original_joint_limit_exceeded", "index_idle_limit_exception", "numerical_qa_pass", "force_rmse_improved"):
        require(p[key].shape == t.shape and p[key].dtype == np.bool_, f"Invalid {key}")
        e[key] = p[key][keep]
    e["frame_valid"] &= e["numerical_qa_pass"]
    sid, eid = original["session_id"], original["episode_id"]
    require(folder.name == eid and folder.parent.parent.name == sid, "Episode/session identity mismatch")
    # Keep session grouping as provenance. The Dataset supplies a separate exact
    # pair_id for InfoNCE; it does not reinterpret sessions as stimulus classes.
    e["stimulus_id"] = np.full(len(keep), sid)
    e["metadata"] = dict(schema_version=2, episode_id=f"{sid}/{eid}", session_id=sid,
        group_id=sid, location_id=(original["config"].get("location_id") if original["config"].get("location_id") not in (None, "unassigned", "unverified", "") else "unspecified:" + sid),
        location_id_basis="recorded_if_known_else_session_group", object_id=original["config"].get("object_id"),
        geometry_id=geometry_id, geometry_source="replay_taxel_template", sensor_id=3, units="m,N,s",
        depth_method=DEPTH_METHOD, depth_definition=report["depth_definition"],
        sim_force_source="mujoco_contact_solver", force_frame="sdk_compression_positive",
        force_convention=FORCE_CONVENTION, taxel_order="identity", taxel_order_basis="user_confirmed",
        synthetic=False, axis_calibrated=False, pairing_verified=False,
        numerical_pairing_verified=True, physical_pairing_status="upstream_in_sample_replay",
        pairing_method="linear_interpolation", pair_tolerance_s=.02, max_interpolation_span_s=.025,
        pair_error_definition="nearest_saved_sim_time_minus_tactile_time",
        max_contact_mismatch_fraction=.1, raw_event_id_kind="ros_publication_not_device_packet",
        mask_policy="all_finite_channels_no_known_bad_taxels; zero_is_not_bad",
        stimulus_id_basis="session_group_only", recommended_alignment="infonce", recommended_positive_mode="paired",
        calibration_group_id=report["bias_sha256"], alignment_evaluation=report["alignment_evaluation"],
        independent_test_eligible=False, source_sha256=source_hashes, upstream_report=report,
        source_recording_metadata=original, split=split)
    validate_episode(e, paired=True)
    ends = window_ends(e)
    metrics = contact_metrics(e)
    real = np.linalg.norm(e["real_force_N"], axis=1) > .1
    sim = e["sim_depth_m"].max(1) > 1e-6
    e["contact_state"] = np.where(real, np.where(sim, "both_contact", "real_only"),
                                  np.where(sim, "sim_only", "both_background"))
    gaps = np.flatnonzero(e["history_break_before"])[1:]
    summary = dict(session_id=sid, episode_id=eid, **metrics,
        original_frames=len(frames), excluded_invalid_frames=len(frames)-count,
        duplicate_events_removed=count-len(keep), valid_frames=int(e["frame_valid"].sum()),
        history_10_windows=len(ends), contact_endpoint_windows=int(real[ends].sum()),
        median_dt_s=float(np.median(np.diff(e["time_s"]))), max_gap_s=float(np.diff(e["time_s"]).max()),
        gaps=[dict(before_output_index=int(i), gap_s=float(e["time_s"][i]-e["time_s"][i-1]),
                   phase_before=str(e["controller_phase"][i-1]), phase_after=str(e["controller_phase"][i])) for i in gaps],
        max_abs_pair_error_ms=float(np.abs(e["pair_error_s"]).max()*1000),
        max_abs_force_detail_delta_ms=float(np.abs(e["force_detail_delta_s"]).max()*1000),
        interpolation_max_errors=errors, raw_positive_z_sim_frames=int((s["force_sim_raw_sensor_N"][:,2]>0).sum()),
        real_negative_z_frames=int((e["real_force_N"][:,2]<0).sum()),
        baseline_force_magnitude_rmse_N=report["baseline_rmse_N"],
        force_rmse_worsened=metrics["force_magnitude_rmse_N"] > report["baseline_rmse_N"],
        index_idle_exception_frames=int(e["index_idle_limit_exception"].sum()),
        phases={phase: contact_metrics(e, e["controller_phase"] == phase)
                for phase in sorted(set(e["controller_phase"].tolist()))})
    for label, contact in (("real", real), ("sim", sim)):
        summary[f"{label}_contact_first_s"] = float(e["time_s"][contact][0]) if contact.any() else None
        summary[f"{label}_contact_last_s"] = float(e["time_s"][contact][-1]) if contact.any() else None
    return e, summary


def combined_metrics(episodes):
    keys = ("real_force_N", "sim_force_N", "sim_depth_m")
    return contact_metrics({k: np.concatenate([e[k] for e in episodes]) for k in keys})


def assessment(audit):
    total = audit["total"]
    lines = ["# ID3 配对数据适配与采集质量", "",
        f"成功适配 {len(audit['sessions'])} 个 session、{len(audit['episodes'])} 段、{total['frames']} 帧。",
        "按用户确认保留 taxel 顺序、压缩为正的三轴合力及凸单元几何深度。模型主体无需修改。",
        "", "| session | 帧数 | 接触帧 >0.1 N | 深度覆盖率 | 全段模长 RMSE N | 接触模长 RMSE N | 活跃深度单元 |",
        "|---|---:|---:|---:|---:|---:|---|"]
    def fmt(x, percent=False):
        return "—" if x is None else (f"{x:.1%}" if percent else f"{x:.3f}")
    for s in audit["sessions"]:
        lines.append(f"| {s['session_id']} | {s['frames']} | {s['contact_frames']} | {fmt(s['depth_coverage'], True)} | {fmt(s['force_magnitude_rmse_N'])} | {fmt(s['contact_force_magnitude_rmse_N'])} | {s['active_sim_taxels']} |")
    lines += ["", "接触判据：真机合力模长 >0.1 N，仿真最大深度 >1 μm；覆盖率只在真机接触帧计算。",
        "力误差均为合力模长差，不表示要求模型两域逐 taxel 峰值一致。",
        "", f"- 文件完整性：{audit['verified_checksums']} 项 SHA-256 通过；逐段真机数值与原始记录、仿真插值结果均已复核。",
        f"- 时间：原始无效帧 {audit['excluded_invalid_frames']}；历史断点 {audit['history_breaks']}；10 帧连续窗口 {audit['history_10_windows']}。窗口不跨 episode、无效帧、缺失录制行或 >0.25 s 间隔。",
        f"- 接触占比：{fmt(total['contact_fraction'], True)}；深度覆盖 {fmt(total['depth_coverage'], True)}；只有真机接触 {total['real_only_frames']} 帧，只有仿真接触 {total['sim_only_frames']} 帧。",
        f"- 空间覆盖：共 {len(total['active_sim_taxels'])}/120 个仿真单元出现正深度：{total['active_sim_taxels']}。重复采集增加了时序样本，但还不足以证明全表面空间泛化。",
        f"- TCP 修正后模长 RMSE 变差的段数：{audit['force_rmse_worsened_episodes']}；保留这些段，不根据误差挑选训练数据。",
        f"- ≥1 N 接触帧的深度覆盖率：{fmt(total['strong_depth_coverage'], True)}。阈值会影响覆盖率，不能只选择较好看的阈值。",
        f"- 只有真机接触的帧按阶段分布：{audit['real_only_by_phase']}。保持阶段与卸载阶段分别检查，避免全段比例掩盖边界误差。",
        "- 每段首次/最后接触时刻见 audit.json；这些是采样阈值边界，不是精确连续接触边界。卸载时真实受力可能滞后于几何深度归零，不擅自平移时间轴。",
        f"- 原始仿真正 Z 帧：{sum(e['raw_positive_z_sim_frames'] for e in audit['episodes'])}；当前 abs(Z) 与固定反号结果相同。",
        f"- 额外食指 idle 限位异常帧：{sum(e['index_idle_exception_frames'] for e in audit['episodes'])}；保留源标记，不修改原始关节角。所有段沿用了上游诊断限位模型。",
        "", "## 输出及训练使用", "",
        "manifest.json 默认把全部 session 放入 align_train，用于输入检查和后续训练准备；没有随机拆帧或生成独立测试分数。",
        "可通过 --split-plan 提供 session 到 split 的映射。相同 TCP bias 组和已知位置不得跨分区。",
        "当前 location/object 未标注，不能声称位置独立；同一批数据用于自己的 bias 估计，测试资格保持 false。",
        "stimulus_id 保留 session 分组；InfoNCE 使用独立的 episode＋触觉事件 pair_id 定义正样本，无需额外类别标签。重叠历史窗口和双背景组合不作为负样本。",
        "geometry.csv 来自显式指定的 120 点回放模板；没有更改坐标、顺序或根据峰值重排。",
        "所有有限通道默认有效，不因未受力而判坏点；这不构成硬件坏点检测。真机数值不再次乘 0.1、不拟合比例、不扣除事后估计零偏。",
        "", "## 后续采集建议", "",
        "1. 电机限值设置完成、手部反馈和 TF 稳定后再开始正式记录，减少 idle 阶段空档。",
        "2. 增加不同接触位置、深度及速度；减少过长 idle，但保留加载前历史与完整卸载。",
        "3. 单独保留校准录制，冻结 TCP bias 后再回放验证/测试组；记录 object_id、location_id。",
        "4. 优先复查误差变大的 session，按加载/保持/卸载分别检查幅值；不要只看全段被背景稀释的 RMSE。", ""]
    return "\n".join(lines)


def import_replay(source, geometry_csv, out, split_plan=None):
    """Accept a delivery ZIP or extracted root and write an atomic v2 export."""
    from .data import read_manifest, SPLITS

    source, geometry_csv, out = map(Path, (source, geometry_csv, out))
    require(not out.exists(), f"Output already exists: {out}")
    geometry = read_geometry_csv(geometry_csv)
    require(geometry.shape == (120, 6), "Expected 120-point geometry")
    geometry_id = "id3_template_sha256:" + digest(geometry_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tacdex-input-") as extracted, \
            tempfile.TemporaryDirectory(prefix=".tacdex-export-", dir=out.parent) as working:
        root = extract_delivery(source, Path(extracted)) if source.is_file() else source
        checks = verify_delivery(root)
        delivery = read_json(root / "manifest.json")
        require(delivery.get("schema") == "id3_paired_sessions_v1" and delivery.get("complete") is True,
                "Unsupported or incomplete delivery")
        session_ids = [s["session_id"] for s in delivery["sessions"]]
        require(len(set(session_ids)) == len(session_ids), "Duplicate session IDs")
        splits = read_json(split_plan) if split_plan else {sid: "align_train" for sid in session_ids}
        require(set(splits) == set(session_ids) and all(v in SPLITS for v in splits.values()),
                "Split plan must map every session ID to a supported split")
        merged = arrays(root / "paired_all.npz")
        manifest = dict(schema_version=2, force_convention=FORCE_CONVENTION,
                        independent_test_eligible=False, episodes=[])
        episodes, stats = [], []
        working = Path(working)
        offsets = merged["episode_offsets"]
        require(offsets.dtype.kind in "iu" and len(offsets) == len(delivery["episodes"])+1 and
                offsets[0] == 0 and offsets[-1] == len(merged["time_s"]) and (np.diff(offsets)>0).all(),
                "Invalid merged episode boundaries")
        seen = set()
        for index, row in enumerate(delivery["episodes"]):
            sid, eid = row["session_id"], row["episode_id"]
            require(sid in splits and (sid, eid) not in seen, "Unknown or duplicate episode")
            seen.add((sid, eid))
            rel = safe_relative(f"sessions/{sid}/episodes/{eid}")
            folder = root / rel
            p = arrays(folder / "paired.npz")
            start, stop = map(int, offsets[index:index+2])
            require(start == row["start"] and stop == row["stop"] and stop-start == row["paired_frames"],
                    "Manifest boundaries mismatch")
            for key in ("time_s", "depth_m", "force_sim_N", "force_sim_raw_sensor_N", "force_real_sdk_N",
                        "taxel_real_sdk_N", "source_stamp_ns", "recorded_frame_index"):
                require(np.array_equal(merged[key][start:stop], p[key]), f"Merged array mismatch: {key}")
            provenance = {k: v for k, v in checks.items() if k.startswith(str(rel)+"/")}
            e, metrics = adapt_episode(folder, geometry, geometry_id, provenance, splits[sid])
            require(e["metadata"]["session_id"] == sid, "Session mismatch")
            name = f"episodes/{sid}/{eid}.npz"
            dest = working / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest, **dict(e, metadata=np.array(json.dumps(e["metadata"]))))
            manifest["episodes"].append(dict(path=name, split=splits[sid]))
            episodes.append(e)
            stats.append(metrics)
        require(len(stats) == delivery["episode_count"] and len(session_ids) == delivery["session_count"] and
                sum(s["frames"]+s["duplicate_events_removed"] for s in stats) == delivery["total_paired_frames"],
                "Delivery counts mismatch")
        write_json(working / "manifest.json", manifest)
        read_manifest(working / "manifest.json")
        shutil.copyfile(geometry_csv, working / "geometry.csv")
        write_json(working / "split_plan.json", splits)
        audit = dict(format="tacdex_replay_audit_v1", source=str(source.resolve()),
            source_sha256=digest(source) if source.is_file() else digest(root / "SHA256SUMS"),
            geometry_sha256=digest(geometry_csv), verified_checksums=len(checks),
            numerical_checks_passed=True, independent_test_eligible=False, total=combined_metrics(episodes),
            sessions=[dict(session_id=sid, **combined_metrics([e for e in episodes if e["metadata"]["session_id"]==sid]))
                      for sid in session_ids], episodes=stats,
            excluded_invalid_frames=sum(s["excluded_invalid_frames"] for s in stats),
            history_breaks=sum(len(s["gaps"]) for s in stats),
            history_10_windows=sum(s["history_10_windows"] for s in stats),
            real_only_by_phase={phase: sum(s["phases"].get(phase, {}).get("real_only_frames", 0) for s in stats)
                                for phase in sorted({p for s in stats for p in s["phases"]})},
            force_rmse_worsened_episodes=sum(s["force_rmse_worsened"] for s in stats))
        write_json(working / "audit.json", audit)
        (working / "assessment.zh-CN.md").write_text(assessment(audit), encoding="utf-8")
        columns = [k for k, v in stats[0].items() if not isinstance(v, (dict, list))]
        with (working / "episodes.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(stats)
        require(not out.exists(), f"Output already exists: {out}")
        working.rename(out)
    return out / "manifest.json"
