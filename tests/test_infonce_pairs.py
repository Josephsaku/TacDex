import copy

import pytest
import torch
from torch.nn import functional as F

from tacdex.losses import alignment_loss, paired_candidates, pretrain_loss
from tacdex.models import ModelConfig, TactSpace
from tacdex.training import make_loader


def test_pair_infonce_matches_symmetric_cross_entropy():
    torch.manual_seed(2)
    real=torch.randn(5,8,requires_grad=True)
    sim=torch.randn(5,8,requires_grad=True)
    ids=[f'pair{i}' for i in range(5)]
    actual=alignment_loss(real,sim,ids,temperature=.2,candidate_mask=torch.ones(5,5,dtype=torch.bool))
    logits=F.normalize(real,dim=-1)@F.normalize(sim,dim=-1).T/.2
    expected=(F.cross_entropy(logits,torch.arange(5))+F.cross_entropy(logits.T,torch.arange(5)))/2
    torch.testing.assert_close(actual,expected)
    actual.backward()
    assert torch.isfinite(real.grad).all() and real.grad.abs().sum()>0
    assert torch.isfinite(sim.grad).all() and sim.grad.abs().sum()>0


def test_overlap_and_background_are_excluded_but_exact_pair_retained():
    batch=dict(pair_id=['a:9','a:10','a:19','b:9'],episode_id=['a','a','a','b'],
               window_start_index=[0,1,10,0],window_end_index=[9,10,19,9],
               contact_active=[False,True,False,False])
    batch.update({k: v for k, v in observation_batch(4).items() if torch.is_tensor(v)})
    allowed,positive=paired_candidates(batch,'cpu')
    assert positive.equal(torch.eye(4,dtype=torch.bool))
    assert allowed.diag().all()
    assert not allowed[0,1]  # overlap
    assert not allowed[1,2]  # shared endpoint counts as overlap
    assert not allowed[0,2]  # two backgrounds, even though temporally disjoint
    assert not allowed[0,3]  # backgrounds across episodes
    assert allowed[1,3]      # contact/background across episodes
    assert allowed.equal(allowed.T)
    plain,_=paired_candidates(batch,'cpu',exclude_background_pairs=False,exclude_overlapping_windows=False)
    assert plain.all()


def test_masked_negative_cannot_change_anchor_denominator():
    real=torch.eye(3,requires_grad=True)
    sim=torch.eye(3,requires_grad=True)
    mask=torch.tensor([[1,0,1],[0,1,0],[1,0,1]],dtype=torch.bool)
    loss=alignment_loss(real,sim,['a','b','c'],temperature=.5,candidate_mask=mask)
    expected=F.cross_entropy(torch.eye(2)/.5,torch.arange(2))
    torch.testing.assert_close(loss,expected)
    loss.backward()
    assert torch.isfinite(real.grad).all()
    assert real.grad[1].abs().sum()==0  # no negatives, no alignment contribution


def test_no_negatives_returns_differentiable_zero_not_mse():
    real=torch.randn(3,4,requires_grad=True);sim=torch.randn(3,4,requires_grad=True)
    loss=alignment_loss(real,sim,['a','b','c'],candidate_mask=torch.eye(3,dtype=torch.bool))
    assert loss.item()==0
    loss.backward()
    assert torch.isfinite(real.grad).all() and real.grad.abs().sum()==0


def test_paired_validation_order_is_mixed_fixed_and_complete():
    cfg=dict(batch_size=4,seed=7,loss=dict(positive_mode='paired'))
    loader=make_loader(list(range(12)),cfg,contrastive=True)
    first=torch.cat(list(loader)).tolist();second=torch.cat(list(loader)).tolist()
    assert first==second
    assert first!=list(range(12))
    assert sorted(first)==list(range(12))


def observation_batch(size=3):
    return dict(
        pair_id=[f'pair{i}' for i in range(size)],
        episode_id=[f'episode{i}' for i in range(size)],
        window_start_index=[0]*size, window_end_index=[1]*size,
        contact_active=[True]*size,
        real=torch.arange(size, dtype=torch.float32)[:, None, None, None].expand(-1, 2, 2, 3).clone(),
        sim=torch.arange(size, dtype=torch.float32)[:, None, None, None].expand(-1, 2, 2, 1).clone(),
        real_mask=torch.ones(size, 2, dtype=torch.bool),
        sim_mask=torch.ones(size, 2, dtype=torch.bool),
        geometry=torch.zeros(size, 2, 6),
        real_force=torch.zeros(size, 2, 3), sim_force=torch.zeros(size, 2, 3))


@pytest.mark.parametrize('domain', ['real', 'sim'])
def test_identical_domain_inputs_excluded_across_episodes_in_both_directions(domain):
    batch = observation_batch()
    batch[domain][1] = batch[domain][0]
    batch['contact_active'] = [False, True, True]  # background / real-only for sim
    legacy, positive = paired_candidates(batch, 'cpu', exclude_identical_inputs=False)
    allowed, corrected_positive = paired_candidates(batch, 'cpu')
    assert legacy[0, 1] and legacy[1, 0]
    assert not allowed[0, 1] and not allowed[1, 0]
    assert allowed[0, 2] and allowed[1, 2]
    assert allowed.equal(allowed.T)
    assert positive.equal(corrected_positive) and positive.equal(torch.eye(3, dtype=torch.bool))
    assert allowed.diag().all()
    # The actual encoder also sees the affected pair as identical.
    model = TactSpace(ModelConfig(taxels=2, history=2, sim_history=2,
                                 width=8, layers=1, heads=2, latent=4)).eval()
    with torch.no_grad():
        z = model.encode(batch, domain)
    torch.testing.assert_close(z[0], z[1])


@pytest.mark.parametrize('difference', ['history', 'force', 'geometry', 'mask', 'nearby'])
def test_observable_differences_remain_valid_negatives(difference):
    batch = observation_batch()
    batch['sim'][1] = batch['sim'][0]
    if difference == 'history':
        batch['sim'][1, 0, 0, 0] = 1  # current frames still identical
    elif difference == 'force':
        batch['sim_force'][1, 0, 0] = 1
    elif difference == 'geometry':
        batch['geometry'][1, 0, 0] = 1
    elif difference == 'mask':
        batch['sim_mask'][1, 0] = False
    else:
        batch['sim'][1, -1, 0, 0] = 1e-8  # exact equality, no broad tolerance
    allowed, _ = paired_candidates(batch, 'cpu')
    assert allowed[0, 1] and allowed[1, 0]


def test_invalid_taxel_values_and_geometry_do_not_make_inputs_distinguishable():
    batch = observation_batch()
    batch['sim'][1] = batch['sim'][0]
    batch['sim_mask'][:2, 1] = False
    batch['sim'][1, :, 1] = 123
    batch['geometry'][1, 1] = 456
    allowed, _ = paired_candidates(batch, 'cpu')
    assert not allowed[0, 1]
    shared_geometry = copy.deepcopy(batch)
    shared_geometry['geometry'] = torch.zeros(2, 6)
    assert paired_candidates(shared_geometry, 'cpu')[0].equal(allowed)


def test_exact_pair_positive_is_preserved_even_for_identical_observations():
    batch = observation_batch()
    batch['sim'][1] = batch['sim'][0]
    batch['pair_id'][1] = batch['pair_id'][0]
    allowed, positive = paired_candidates(batch, 'cpu')
    assert positive[0, 1] and positive[1, 0]
    assert allowed[positive].all()


@pytest.mark.parametrize('use_force', [True, False])
def test_pretrain_uses_enabled_force_and_keeps_reconstruction_gradients(use_force):
    torch.manual_seed(7)
    batch = observation_batch()
    batch['sim'].zero_()
    batch['sim_force'][:, 0, 0] = torch.arange(3)
    model = TactSpace(ModelConfig(taxels=2, history=2, sim_history=2,
                                 width=8, layers=1, heads=2, latent=4,
                                 use_module_force=use_force))
    z, decoded = model(batch)
    loss, metrics = pretrain_loss(batch, z, decoded, positive_mode='paired')
    legacy_loss, legacy = pretrain_loss(batch, z, decoded, positive_mode='paired',
                                       exclude_identical_inputs=False)
    torch.testing.assert_close(metrics['reconstruction'], legacy['reconstruction'])
    if use_force:
        assert metrics['alignment_negative_count'] == 2
        torch.testing.assert_close(loss, legacy_loss)
    else:
        assert metrics['alignment'] == 0
        assert metrics['alignment_anchor_fraction'] == 0
        assert metrics['alignment_negative_count'] == 0
        assert legacy['alignment'] > 0
    loss.backward()
    for encoder in model.encoders.values():
        # A zero input has zero input-projection weight gradient; the bias and
        # output projection still demonstrate that reconstruction trains it.
        for parameter in (encoder.value.bias, encoder.output[1].weight):
            assert torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().sum() > 0
