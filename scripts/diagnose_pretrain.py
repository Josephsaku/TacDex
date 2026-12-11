"""Read-only checkpoint diagnosis; no optimizer, parameter updates, or retraining."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from tacdex.data import EpisodeDataset, Normalizer, load_episode, read_manifest
from tacdex.losses import paired_candidates
from tacdex.models import ModelConfig, TactSpace
from tacdex.training import make_loader, seed_all, to_device


def write(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def latent_summary(z):
    if len(z)<2:return dict(samples=len(z))
    z=z.astype(np.float64)
    centered=z-z.mean(0)
    ev=np.maximum(np.linalg.eigvalsh(centered.T@centered/len(z)),0)
    p=ev/ev.sum() if ev.sum()>0 else np.zeros_like(ev)
    return dict(samples=len(z),mean_std=float(z.std(0).mean()),
                effective_rank=float(np.exp(-np.sum(p[p>0]*np.log(p[p>0])))) if ev.sum()>1e-12 else 0.,
                top_component_variance_fraction=float(p.max()) if ev.sum()>1e-12 else None,
                mean_norm=float(np.linalg.norm(z,axis=1).mean()))


def summarize(values,selected):
    out=dict(samples=int(selected.sum()))
    if not selected.any():return out
    for k,v in values.items():
        if k not in ('phase','episode','contact_state'):
            out[k]=float(np.mean(v[selected]))
    for source in ('real','sim'):
        denom=float(values['depth_contact_cells'][selected].sum())
        out[f'{source}_depth_contact_mae_um']=float(values[f'{source}_depth_contact_error_sum_um'][selected].sum()/denom) if denom else None
    denom=float(values['depth_contact_cells'][selected].sum())
    out['zero_depth_contact_mae_um']=float(values['zero_depth_contact_error_sum_um'][selected].sum()/denom) if denom else None
    return out


@torch.no_grad()
def evaluate(model,ds,cfg,device):
    loader=make_loader(ds,cfg,shuffle=False,contrastive=True)
    epmap={e['metadata']['episode_id']:e for e in ds.episodes}
    records={};zs={d:[] for d in ('real','sim')}
    zero_count=0;zero_sum={};zero_sq={}
    sim_scale=ds.normalizer.stats['sim'][0]
    for batch in loader:
        phases=[];states=[]
        for eid,idx in zip(batch['episode_id'],batch['window_end_index'].tolist()):
            e=epmap[eid];phases.append(str(e['controller_phase'][idx]));states.append(str(e['contact_state'][idx]))
        b=to_device(batch,device);z,decoded=model(b);n=len(b['sim'])
        v=dict(phase=np.asarray(phases),episode=np.asarray(batch['episode_id']),contact_state=np.asarray(states))
        for domain in z:zs[domain].append(z[domain].cpu().numpy())
        total_recon=torch.zeros(n,device=device)
        for source in ('real','sim'):
            for target in ('real','sim'):
                mask=b[f'{target}_mask'][:,None,:,None].expand_as(b[target])
                se=(decoded[source][target]-b[target]).square()
                local=(se*mask).flatten(1).sum(1)/mask.flatten(1).sum(1)
                force=(decoded[source][target+'_force']-b[target+'_force']).square().flatten(1).mean(1)
                key=f'{source}_to_{target}'
                v[key+'_taxels']=local.cpu().numpy();v[key+'_force']=force.cpu().numpy()
                path=(local+cfg['loss']['force_weight']*force)/(1+cfg['loss']['force_weight'])
                v[key]=path.cpu().numpy();total_recon+=path/4
            target=b['sim'][:,-1,:,0]*sim_scale*1e6
            pred=decoded[source]['sim'][:,-1,:,0].clamp_min(0)*sim_scale*1e6
            contact=target>1
            v[source+'_depth_full_mae_um']=(pred-target).abs().mean(1).cpu().numpy()
            v[source+'_depth_contact_error_sum_um']=((pred-target).abs()*contact).sum(1).cpu().numpy()
            v[source+'_predicted_depth_sum_um']=pred.sum(1).cpu().numpy()
            v[source+'_depth_peak_matches']=((pred.argmax(1)==target.argmax(1))&contact.any(1)).float().cpu().numpy()
            for taxel in (49,60,61,72,73):
                v[f'{source}_depth_cell_{taxel}_pred_um']=pred[:,taxel].cpu().numpy()
                v[f'depth_cell_{taxel}_target_um']=target[:,taxel].cpu().numpy()
        v['depth_contact_cells']=contact.sum(1).cpu().numpy()
        v['zero_depth_full_mae_um']=target.mean(1).cpu().numpy()
        v['zero_depth_contact_error_sum_um']=(target*contact).sum(1).cpu().numpy()
        for domain in ('real','sim'):
            v['zero_'+domain+'_taxel_mse']=b[domain].square().flatten(1).mean(1).cpu().numpy()
            v['zero_'+domain+'_force_mse']=b[domain+'_force'].square().flatten(1).mean(1).cpu().numpy()
        allowed,positive=paired_candidates(b,device,exclude_overlapping_windows=cfg['loss']['exclude_overlapping_windows'],
                                          exclude_background_pairs=cfg['loss']['exclude_background_pairs'],
                                          exclude_identical_inputs=cfg['loss'].get('exclude_identical_inputs', False),
                                          use_module_force=model.config.use_module_force)
        logits=z['real']@z['sim'].T/cfg['loss']['temperature']
        directional=[]
        for name,scores,candidates in [('real_to_sim',logits,allowed),('sim_to_real',logits.T,allowed.T)]:
            logp=scores.masked_fill(~candidates,-torch.inf).log_softmax(1)
            directional.append(-logp.diag())
            peak=scores.masked_fill(~candidates,-torch.inf).max(1).values
            tied=(scores-peak[:,None]).abs()<1e-6
            tied &= candidates
            v[name+'_retrieval_top1_tie_adjusted']=(tied.diag().float()/tied.sum(1)).cpu().numpy()
        v['alignment']=torch.stack(directional).mean(0).cpu().numpy()
        v['reconstruction']=total_recon.cpu().numpy()
        v['total']=v['alignment']+v['reconstruction']
        neg=(allowed&~positive).sum(1)
        v['alignment_eligible']=(neg>0).float().cpu().numpy()
        v['negative_count']=neg.cpu().numpy();v['uniform_logit_alignment']=torch.log1p(neg.float()).cpu().numpy()
        v['retrieval_random_chance']=(1/(neg+1).float()).cpu().numpy()
        v['paired_cosine']=(z['real']*z['sim']).sum(1).cpu().numpy()
        sim_features=torch.cat([b['sim'].flatten(1),b['sim_force'].flatten(1)],1)
        identical=(sim_features[:,None]==sim_features[None,:]).all(2)
        v['identical_sim_negative_count']=(identical&allowed&~positive).sum(1).cpu().numpy()
        v['has_identical_sim_negative']=((identical&allowed&~positive).any(1)).float().cpu().numpy()
        zero=(sim_features==0).all(1);v['sim_input_exact_zero']=zero.float().cpu().numpy()
        zero_count+=int(zero.sum())
        for key in ('real','real_force'):
            flat=b[key][zero].double().flatten(1)
            zero_sum[key]=zero_sum.get(key,0)+flat.sum(0).cpu().numpy()
            zero_sq[key]=zero_sq.get(key,0)+flat.square().sum(0).cpu().numpy()
        for key,value in v.items():records.setdefault(key,[]).append(value)
    values={k:np.concatenate(v) for k,v in records.items()};zall={d:np.concatenate(v) for d,v in zs.items()}
    allsel=np.ones(len(values['phase']),dtype=bool)
    result=dict(overall=summarize(values,allsel),
                phases={p:summarize(values,values['phase']==p) for p in np.unique(values['phase'])},
                contact_states={p:summarize(values,values['contact_state']==p) for p in np.unique(values['contact_state'])},
                episodes={p:summarize(values,values['episode']==p) for p in np.unique(values['episode'])},
                embeddings={d:{'all':latent_summary(zall[d]),
                               'both_contact':latent_summary(zall[d][values['contact_state']=='both_contact']),
                               'both_background':latent_summary(zall[d][values['contact_state']=='both_background'])} for d in zall})
    floor={k:float(np.maximum(zero_sq[k]/zero_count-(zero_sum[k]/zero_count)**2,0).mean()) for k in zero_sum}
    result['identical_zero_sim_input']=dict(samples=zero_count,fraction=zero_count/len(allsel),
        real_history_conditional_variance_mse=floor['real'],real_force_history_conditional_variance_mse=floor['real_force'],
        contribution_to_full_sim_to_real_loss_lower_bound=(floor['real']+floor['real_force'])/2*zero_count/len(allsel),
        note='Empirical conditional-mean lower bound for the exact-zero simulation input group only; assumes identical geometry/masks, as checked for this dataset.')
    return result


def history_ambiguity(ds):
    result={}
    for h in (1, ds.config.history):
        targets={k:[] for k in ('real','real_force')}
        for ei,i in ds.index:
            e=ds.episodes[ei]
            if np.any(e['sim_depth_m'][i-h+1:i+1]) or np.any(e['sim_force_N'][i-h+1:i+1]):continue
            start=i-ds.config.history+1
            targets['real'].append(e['real_taxel_N'][start:i+1]/np.asarray(ds.normalizer.stats['real']))
            targets['real_force'].append(e['real_force_N'][start:i+1]/np.asarray(ds.normalizer.stats['real_force']))
        count=len(targets['real'])
        var={k:float(np.var(v,axis=0).mean()) for k,v in targets.items()} if count else {}
        result[str(h)]=dict(sim_history=h,zero_sim_input_windows=count,total_windows=len(ds),
            conditional_variance=var,contribution_to_sim_to_real_lower_bound=
            (var['real']+var['real_force'])/2*count/len(ds) if count else 0.)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--manifest',required=True)
    parser.add_argument('--out',required=True);parser.add_argument('--device',default='cuda');args=parser.parse_args()
    run=Path(args.run);out=Path(args.out)
    if out.exists():raise FileExistsError(out)
    cfg=json.loads((run/'config.json').read_text());metrics=json.loads((run/'metrics.json').read_text())
    if cfg.get('loss', {}).get('positive_mode') == 'multipositive':
        raise ValueError('This historical diagnosis assumes one-to-one dense reconstruction; use check_multipositive.py and the saved physics metrics')
    m=read_manifest(args.manifest);checkpoints={n:torch.load(run/(n+'.pt'),map_location='cpu',weights_only=True) for n in ('best','last')}
    require_hash=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
    for c in checkpoints.values():assert c['manifest_sha256']==require_hash and c['config']==cfg
    torch.set_num_threads(4);seed_all(cfg['seed']);initial=TactSpace(ModelConfig(**cfg['model']))
    init=initial.state_dict();parameter_names=list(dict(initial.named_parameters()))
    freezing={}
    for name,c in checkpoints.items():
        opt=c['optimizer'];param_ids=[i for g in opt['param_groups'] for i in g['params']]
        assert len(param_ids)==len(parameter_names)
        groups={}
        for prefix in ('encoders.real.','encoders.sim.','decoder.','decode_real.','decode_sim.','decode_forces.'):
            names=[k for k in parameter_names if k.startswith(prefix)]
            delta=sum(float((c['model'][k]-init[k]).double().square().sum()) for k in names)**.5
            base=sum(float(init[k].double().square().sum()) for k in names)**.5
            steps=[int(opt['state'][param_ids[parameter_names.index(k)]]['step']) for k in names]
            groups[prefix]=dict(parameter_tensors=len(names),changed_tensors=sum(not torch.equal(c['model'][k],init[k]) for k in names),
                                relative_l2_change=delta/base,optimizer_steps_min=min(steps),optimizer_steps_max=max(steps))
        freezing[name]=dict(epoch=c['epoch'],groups=groups)
    norm=Normalizer(checkpoints['last']['normalization']);device=torch.device(args.device)
    ds={split:EpisodeDataset(m,split,initial.config,norm,paired=True,max_history_gap_s=cfg['max_history_gap_s']) for split in ('align_train','align_val')}
    data_summary={}
    for split,data in ds.items():
        depth=np.concatenate([e['sim_depth_m'] for e in data.episodes]);real=np.concatenate([e['real_taxel_N'] for e in data.episodes])
        data_summary[split]=dict(episodes=len(data.episodes),windows=len(data),frames=len(depth),
          positive_depth_frames_per_taxel={str(i):int((depth[:,i]>1e-6).sum()) for i in (49,60,61,72,73)},
          total_depth_um_per_taxel={str(i):float(depth[:,i].sum()*1e6) for i in (49,60,61,72,73)},
          real_active_taxels=int((np.linalg.norm(real,axis=-1)>.1).any(0).sum()))
        x=depth[:,60]*1e6;x=x[x>1]
        data_summary[split]['cell60_positive_depth_um']=dict(count=len(x),mean=float(x.mean()),
            median=float(np.median(x)),maximum=float(x.max()))
    results={}
    model=TactSpace(initial.config).to(device).eval()
    for name,c in checkpoints.items():
        model.load_state_dict(c['model']);results[name]={}
        for split,data in ds.items():
            results[name][split]=evaluate(model,data,cfg,device)
            r=results[name][split]['overall'];print(name,split,'total',r['total'],'align',r['alignment'],'recon',r['reconstruction'],flush=True)
    out.mkdir(parents=True)
    result=dict(scope='Read-only evaluation of best/last, no training or optimizer updates',config=cfg,
                manifest_sha256=require_hash,checkpoint_sha256={k:hashlib.sha256((run/(k+'.pt')).read_bytes()).hexdigest() for k in checkpoints},
                freezing=freezing,data=data_summary,history=metrics,evaluation=results)
    write(out/'diagnostics.json',result)
    write(out/'history_ambiguity.json',{split:history_ambiguity(data) for split,data in ds.items()})
    print(out/'diagnostics.json')


if __name__=='__main__':main()
