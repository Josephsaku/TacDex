"""Exercise every exported window and both model branches; no training metrics."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from tacdex.data import EpisodeDataset, Normalizer, load_episode, read_manifest
from tacdex.losses import pretrain_loss
from tacdex.models import ModelConfig, TactSpace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(7)
    torch.set_num_threads(2)
    manifest = read_manifest(args.manifest)
    episodes = [load_episode(r['resolved_path']) for r in manifest['episodes'] if r['split']=='align_train']
    norm = Normalizer.fit(episodes)
    config = ModelConfig()
    ds = EpisodeDataset(manifest, 'align_train', config, norm, paired=True)
    selection = {}
    for k, (ei, i) in enumerate(ds.index):
        sample = ds[k]
        for key, value in sample.items():
            if torch.is_tensor(value) and not torch.isfinite(value).all():
                raise ValueError(f'Nonfinite window {k}: {key}')
        episode = ds.episodes[ei]
        kind = bool(np.linalg.norm(episode['real_force_N'][i]) > .1)
        previous = selection.get((ei, kind))
        if previous is None or (kind and episode['sim_depth_m'][i].max() >
                                episode['sim_depth_m'][ds.index[previous][1]].max()):
            selection[ei, kind] = k
    model = TactSpace(config)
    checked = 0
    nonzero = {(domain, name): False for domain in ('real', 'sim')
               for name in ('value', 'force', 'decode_force')}
    for batch in DataLoader(Subset(ds, list(selection.values())), batch_size=4):
        model.zero_grad(set_to_none=True)
        z, decoded = model(batch)
        loss, _ = pretrain_loss(batch, z, decoded, alignment='mse')
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite forward loss')
        loss.backward()
        for domain in ('real', 'sim'):
            for name, layer in (('value', model.encoders[domain].value),
                                ('force', model.encoders[domain].force),
                                ('decode_force', model.decode_forces[domain])):
                grad = layer.weight.grad
                if grad is None or not torch.isfinite(grad).all():
                    raise ValueError(f'Missing/nonfinite gradient: {domain}/{name}')
                nonzero[domain, name] |= bool(grad.abs().sum() > 0)
        checked += len(batch['sim'])
    if not all(nonzero.values()):
        raise ValueError(f'No gradient signal across selected contact/background windows: {nonzero}')
    result = dict(passed=True, episodes=len(ds.episodes), windows_checked=len(ds),
                  model_windows_checked=checked, model_config=asdict(config),
                  real_shape=[10,120,3], sim_shape=[1,120,1],
                  real_force_shape=[10,3], sim_force_shape=[1,3],
                  geometry_shape=[120,6], alignment='mse', device='cpu',
                  normalization=norm.stats,
                  scope='Finite input windows and forward/backward integration only; no parameter updates or performance claim')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('normalization','model_config')},indent=2))


if __name__=='__main__':
    main()
