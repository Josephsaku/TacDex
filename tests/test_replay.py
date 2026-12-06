"""Replay adapter tests use miniature deliveries, never machine-local recordings."""
import json
import zipfile

import numpy as np
import pytest

from tacdex.data import EpisodeDataset, Normalizer, load_episode, read_manifest, validate_episode
from tacdex.models import ModelConfig
from tacdex.replay import (deduplicate_events, digest, import_replay, interpolation_trace,
                           window_ends, write_json)


def package(root, target):
    entries = sorted(p for p in root.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    (root / 'SHA256SUMS').write_text(''.join(f'{digest(p)}  {p.relative_to(root)}\n' for p in entries))
    with zipfile.ZipFile(target, 'w') as archive:
        for p in root.rglob('*'):
            if p.is_file():
                archive.write(p, 'delivery/' + str(p.relative_to(root)))


@pytest.fixture
def delivery(tmp_path):
    root = tmp_path / 'source'
    folder = root / 'sessions/s1/episodes/e1'
    raw = folder / 'recording'
    raw.mkdir(parents=True)
    n = 24
    t = .1*np.arange(n)
    st = np.arange(232)*.01
    depth = np.full((n, 120), 2e-6)
    force = np.tile([.2, -.3, 1.], (n, 1))
    signed = force * [1, 1, -1]
    taxels = np.arange(n*120*3).reshape(n,120,3)*1e-5
    stamps = 1_790_000_000_000_000_000 + np.rint(t*1e9).astype(np.int64)
    frames = [dict(valid=True, source_stamp_ns=int(stamps[i]), controller_phase='hold',
                   id3=dict(sensor_id=3, source_stamp_ns=int(stamps[i]), event_id=10+i, taxel_N=taxels[i].tolist()),
                   id3_resultant=dict(sensor_id=3, source_stamp_ns=int(stamps[i])-1000, event_id=100+i,
                                      force_N=force[i].tolist())) for i in range(n)]
    (raw/'frames.jsonl').write_text('\n'.join(json.dumps(f) for f in frames))
    write_json(raw/'metadata.json', dict(session_id='s1', episode_id='e1', synthetic=False,
                                       config=dict(object_id='unassigned', location_id='unassigned')))
    write_json(folder.parent.parent/'bias.json', dict(mode='shared-median'))
    report = dict(complete=True, method='hybrid', query_cells_entered_solver=False,
                  force_schema='id3_compression_positive_v1', depth_definition='convex cell distance',
                  baseline_rmse_N=.5, alignment_evaluation='in-sample',
                  bias_sha256=digest(folder.parent.parent/'bias.json'),
                  input_sha256={str(p): digest(p) for p in raw.iterdir()})
    write_json(folder/'report.json', report)
    p=dict(time_s=t, depth_m=depth, force_sim_N=force, force_sim_raw_sensor_N=signed,
           taxel_real_sdk_N=taxels, force_real_sdk_N=force, source_stamp_ns=stamps,
           recorded_frame_index=np.arange(n), controller_phase=np.full(n,'hold'),
           original_joint_limit_exceeded=np.ones(n,dtype=bool), index_idle_limit_exception=np.zeros(n,dtype=bool),
           numerical_qa_pass=np.ones(n,dtype=bool), force_rmse_improved=np.ones(n,dtype=bool))
    np.savez_compressed(folder/'paired.npz', **p)
    np.savez_compressed(folder/'simulation.npz', time_s=st, depth_m=np.full((len(st),120),2e-6),
                        force_sim_N=np.tile(force[0],(len(st),1)),
                        force_sim_raw_sensor_N=np.tile(signed[0],(len(st),1)))
    np.savez_compressed(root/'paired_all.npz', **p, episode_offsets=[0,n])
    write_json(root/'manifest.json', dict(schema='id3_paired_sessions_v1', complete=True,
        session_count=1, episode_count=1, total_paired_frames=n, sessions=[dict(session_id='s1')],
        episodes=[dict(session_id='s1', episode_id='e1',start=0,stop=n,paired_frames=n)]))
    geometry = tmp_path/'geometry.csv'
    geometry.write_text('taxel_id,x_mm,y_mm,z_mm,nx,ny,nz\n'+
                        ''.join(f'{i},{i*.1},0,0,0,0,1\n' for i in range(120)))
    archive=tmp_path/'input.zip'
    package(root,archive)
    return root, folder, geometry, archive


def test_zip_to_model_preserves_channels_and_labels(delivery,tmp_path):
    root, folder, geometry, archive = delivery
    out=tmp_path/'adapted'
    manifest=import_replay(archive,geometry,out)
    m=read_manifest(manifest)
    e=load_episode(m['episodes'][0]['resolved_path'])
    with np.load(folder/'paired.npz') as p:
        for target, source in [('real_taxel_N','taxel_real_sdk_N'),('real_force_N','force_real_sdk_N'),
                               ('sim_depth_m','depth_m'),('sim_force_N','force_sim_N')]:
            np.testing.assert_array_equal(e[target],p[source])
    assert not e['metadata']['axis_calibrated']
    assert not e['metadata']['pairing_verified']
    assert e['metadata']['numerical_pairing_verified']
    assert e['stimulus_id'].tolist()==['s1']*24
    ds=EpisodeDataset(m,'align_train',ModelConfig(),Normalizer.fit([e]),paired=True)
    assert len(ds)==15
    assert ds[0]['real'].shape==(10,120,3)
    assert ds[0]['sim'].shape==(1,120,1)
    assert json.loads((out/'audit.json').read_text())['history_10_windows']==15
    with pytest.raises(ValueError,match='already exists'):
        import_replay(archive,geometry,out)


def test_checksum_damage_has_no_partial_output(delivery,tmp_path):
    root,folder,geometry,archive=delivery
    (folder/'report.json').write_text('{}')
    out=tmp_path/'bad'
    with pytest.raises(ValueError,match='checksum'):
        import_replay(root,geometry,out)
    assert not out.exists()


def test_interpolation_long_gap_outside_and_signed_error():
    trace=interpolation_trace(np.array([-.001,.004,.01,.02,.999,1.002]),np.array([0.,.01,1.]))
    assert trace['temporal_valid'].tolist()==[False,True,True,False,False,False]
    assert trace['pair_error_s'][1]==pytest.approx(-.004)
    assert trace['sim_right_weight'][1]==pytest.approx(.4)
    assert trace['sim_left_index'][2]==trace['sim_right_index'][2]==1


def test_dedup_never_uses_force_equality():
    force=np.zeros((4,3)); taxel=np.zeros((4,120,3))
    keep=deduplicate_events(np.array([1,1,2,3]),np.array([10,10,20,30]),taxel,force)
    assert keep.tolist()==[0,2,3]
    with pytest.raises(ValueError,match='Conflicting'):
        deduplicate_events(np.array([1,1,2,3]),np.array([10,11,20,30]),taxel,force)


def test_explicit_break_stops_history_even_with_small_time_gap(delivery,tmp_path):
    _,_,geometry,archive=delivery
    m=read_manifest(import_replay(archive,geometry,tmp_path/'data'))
    path=m['episodes'][0]['resolved_path']; e=load_episode(path)
    e['history_break_before'][12]=True
    np.savez_compressed(path,**dict(e,metadata=np.array(json.dumps(e['metadata']))))
    ds=EpisodeDataset(m,'align_train',ModelConfig(),Normalizer.fit([e]),paired=True)
    assert [i for _,i in ds.index]==[9,10,11,21,22,23]
    assert window_ends(e).tolist()==[9,10,11,21,22,23]


@pytest.mark.parametrize('corruption',['force_sign','bracket','pair_error','frame_name'])
def test_export_contract_rejects_corruption(delivery,tmp_path,corruption):
    _,_,geometry,archive=delivery
    m=read_manifest(import_replay(archive,geometry,tmp_path/'data'))
    e=load_episode(m['episodes'][0]['resolved_path'])
    if corruption=='force_sign': e['sim_force_N'][:,2]*=-1
    elif corruption=='bracket': e['sim_right_time_s'][3]+=.2
    elif corruption=='pair_error': e['pair_error_s'][3]+=.001
    else: e['metadata']['force_frame']='sensor_local'
    with pytest.raises(ValueError): validate_episode(e,True)


def test_in_sample_cannot_be_marked_independent_test(delivery,tmp_path):
    _,_,geometry,archive=delivery
    plan=tmp_path/'plan.json';write_json(plan,{'s1':'test_id'})
    with pytest.raises(ValueError,match='independent test'):
        import_replay(archive,geometry,tmp_path/'data',plan)
    assert not (tmp_path/'data').exists()


def test_zip_path_traversal_rejected(delivery,tmp_path):
    _,_,geometry,_=delivery
    archive=tmp_path/'unsafe.zip'
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('../outside.txt','bad')
    with pytest.raises(ValueError,match='Unsafe'):
        import_replay(archive,geometry,tmp_path/'data')
    assert not (tmp_path/'outside.txt').exists()


def test_recorded_pairs_use_infonce_without_stimulus_classes(delivery,tmp_path):
    import torch
    from tacdex.models import TactSpace
    from tacdex.losses import pretrain_loss
    from torch.utils.data import DataLoader,Subset
    _,_,geometry,archive=delivery
    m=read_manifest(import_replay(archive,geometry,tmp_path/'data'))
    e=load_episode(m['episodes'][0]['resolved_path'])
    cfg=ModelConfig(width=16,heads=2,layers=1,latent=8)
    ds=EpisodeDataset(m,'align_train',cfg,Normalizer.fit([e]),paired=True)
    # Non-overlapping histories within the same episode/session.
    batch=next(iter(DataLoader(Subset(ds,[0,10]),batch_size=2)))
    assert len(set(batch['stimulus_id']))==1
    assert len(set(batch['pair_id']))==2
    model=TactSpace(cfg)
    z,decoded=model(batch)
    loss,metrics=pretrain_loss(batch,z,decoded,alignment='infonce',positive_mode='paired')
    # This miniature delivery has identical nonzero sim depth AND force in
    # every frame. Distinct event IDs cannot make those observations negatives.
    assert torch.equal(batch['sim'][0],batch['sim'][1])
    assert torch.equal(batch['sim_force'][0],batch['sim_force'][1])
    assert metrics['alignment_anchor_fraction']==0
    assert metrics['alignment']==0
    # A distinguishable force input restores paired InfoNCE even though the
    # manually assigned stimulus/session label remains the same.
    batch['sim_force'][1,0,0]+=1
    z,decoded=model(batch)
    loss,metrics=pretrain_loss(batch,z,decoded,alignment='infonce',positive_mode='paired')
    assert metrics['alignment_anchor_fraction']==1
    assert metrics['alignment_negative_count']==1
    assert all(k in metrics for k in ('real_to_real','real_to_sim','sim_to_real','sim_to_sim'))
    loss.backward()
    assert torch.isfinite(loss)
    for domain in ('real','sim'):
        assert model.encoders[domain].value.weight.grad.abs().sum()>0
