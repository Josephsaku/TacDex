"""Check configured pair InfoNCE batches and two forwards; never train or save weights."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from tacdex.data import EpisodeDataset, Normalizer, load_episode, read_manifest
from tacdex.losses import paired_candidates, pretrain_loss
from tacdex.models import ModelConfig, TactSpace
from tacdex.training import make_loader, seed_all


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--experiment',required=True)
    parser.add_argument('--out', help='New report path; defaults to experiment/infonce_check.json')
    args=parser.parse_args()
    root=Path(args.experiment)
    out=Path(args.out) if args.out else root/'infonce_check.json'
    if out.exists():raise FileExistsError(out)
    cfg=json.loads((root/'pretrain.json').read_text())
    if cfg.get('loss', {}).get('positive_mode') == 'multipositive':
        raise ValueError('Use scripts/check_multipositive.py for rectangular candidate graphs')
    cfg['loss'].setdefault('exclude_identical_inputs', True)
    assert cfg['loss']['alignment']=='infonce' and cfg['loss']['positive_mode']=='paired'
    seed_all(cfg['seed']);torch.set_num_threads(2)
    m=read_manifest(root/'manifest.json')
    train=[load_episode(r['resolved_path']) for r in m['episodes'] if r['split']=='align_train']
    norm=Normalizer.fit(train);mc=ModelConfig(**cfg['model'])
    loaders={s:make_loader(EpisodeDataset(m,s,mc,norm,paired=True,max_history_gap_s=cfg['max_history_gap_s']),
                          cfg,shuffle=s=='align_train',contrastive=True) for s in ('align_train','align_val')}
    model=TactSpace(mc).eval()
    results={}
    for split,loader in loaders.items():
        samples=eligible=negatives=zero_batches=removed=old_identical=remaining_identical=0
        first=None
        for batch in loader:
            if first is None:first=batch
            for value in batch.values():
                if torch.is_tensor(value):assert torch.isfinite(value).all()
            mask,positive=paired_candidates(batch,'cpu',exclude_overlapping_windows=cfg['loss']['exclude_overlapping_windows'],
                                            exclude_background_pairs=cfg['loss']['exclude_background_pairs'],
                                            exclude_identical_inputs=cfg['loss']['exclude_identical_inputs'],
                                            use_module_force=mc.use_module_force)
            legacy,_=paired_candidates(batch,'cpu',exclude_overlapping_windows=cfg['loss']['exclude_overlapping_windows'],
                                       exclude_background_pairs=cfg['loss']['exclude_background_pairs'],
                                       exclude_identical_inputs=False)
            # Independent broadcast equality audit, including masks/geometry.
            indistinguishable=torch.zeros_like(mask)
            for domain in ('real','sim'):
                valid=batch[domain+'_mask']
                values=batch[domain].masked_fill(~valid[:,None,:,None],0)
                geometry=batch['geometry'].masked_fill(~valid[:,:,None],0)
                features=[values.flatten(1),geometry.flatten(1),valid.float()]
                if mc.use_module_force:features.append(batch[domain+'_force'].flatten(1))
                features=torch.cat(features,1)
                indistinguishable |= (features[:,None,:]==features[None,:,:]).all(2)
            old_identical+=int((legacy&~positive&indistinguishable).sum())
            remaining_identical+=int((mask&~positive&indistinguishable).sum())
            removed+=int((legacy&~mask).sum())
            counts=(mask&~positive).sum(1)
            assert positive.diag().all() and mask.diag().all() and mask.equal(mask.T)
            assert len(set(batch['pair_id']))==len(batch['pair_id'])
            samples+=len(counts);eligible+=int((counts>0).sum());negatives+=int(counts.sum());zero_batches+=int(not (counts>0).any())
        with torch.no_grad():
            z,decoded=model(first)
            loss,metrics=pretrain_loss(first,z,decoded,**cfg['loss'])
        assert torch.isfinite(loss) and eligible>0
        results[split]=dict(samples=samples,batches=len(loader),eligible_anchors=eligible,
                           eligible_anchor_fraction=eligible/samples,mean_negatives=negatives/samples,
                           batches_without_negatives=zero_batches,
                           removed_directed_negatives=removed,
                           legacy_identical_directed_negatives=old_identical,
                           remaining_identical_directed_negatives=remaining_identical,
                           forward_metrics={k:float(v) for k,v in metrics.items()})
        if cfg['loss']['exclude_identical_inputs']:assert remaining_identical==0
    assert all(p.grad is None for p in model.parameters())
    result=dict(passed=True,training_started=False,optimizer_steps=0,weights_saved=False,
                scope='One seeded loader pass plus one no-grad random-model forward per split; not training performance',
                config_sha256=hashlib.sha256((root/'pretrain.json').read_bytes()).hexdigest(),
                manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
                loss_config=cfg['loss'],splits=results)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({s:{k:v for k,v in r.items() if k!='forward_metrics'} for s,r in results.items()},indent=2))


if __name__=='__main__':main()
