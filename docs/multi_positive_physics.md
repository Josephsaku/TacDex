# Multi-positive state alignment and contact-physics supervision

`configs/multi_pretrain.json` is the new training entry point. Existing experiment
configs and checkpoints retain their original paired/dense reconstruction behavior.

## Objective and configuration

The new objective is

```
total = recon_weight * self_reconstruction
      + align_weight * multi_positive_alignment
      + physics_weight * cross_physics
```

Defaults are `recon_weight=1`, `align_weight=1`, `physics_weight=0.2`.
`loss.force_weight` controls the force contribution inside **self reconstruction**.
For each domain, `(taxel_MSE + force_weight * force_MSE)/(1+force_weight)` is
computed over valid elements; the two domains are averaged. Both retain their
full configured history and taxel resolution. Dense cross-domain reconstruction
is disabled (`cross_reconstruction=false`).

The encoder outputs features `h`. Self reconstruction uses `h`; domain projection
heads produce unit-norm `z` for contrastive learning, physical prediction and
frozen probes. `model.projection_head` is configurable. Target-domain physics
heads predict a contact logit, a 3D centroid, a sigmoid activation fraction, and
three force components. `model.physics_heads=true` is required when the physics
weight is positive. These models need new training; legacy checkpoint loading
still uses the legacy architecture when the new flags are absent.

Physics defaults (`loss.physics`) are:

| Key | Default | Meaning |
|---|---:|---|
| `contact_weight` | 1 | BCE with logits; contact and background frames |
| `centroid_weight` | 1 | Radial SmoothL1 of centroid distance after tolerance |
| `activation_weight` | 0.5 | SmoothL1 of soft activation-fraction residual |
| `force_weight` | 1 | Mean per-axis SmoothL1 of normalized force residual |
| `centroid_scale_m` | 0.01 | Physical length scale of centroid predictions/residuals |
| `centroid_tolerance_m` | 0 | Dead zone; increase only with measured positioning uncertainty |
| `activation_scale` | 1 | Scale of activation-fraction residual |
| `huber_beta` | 1 | SmoothL1 transition in normalized residual units |

`cross_physics = (contact + centroid + 0.5*activation + force)/3.5` with the
configured coefficients substituted. Each term averages targets per anchor,
then valid anchors, then the two directions. An unavailable term is zero; its
configured coefficient remains in the overall coefficient sum. Setting an
individual coefficient to zero disables its optimization contribution. At least
one internal coefficient must be positive. Set the outer `physics_weight=0` for
the full physics ablation.

Centroids are depth-weighted in simulation and positive-normal-load-weighted in
real data, with invalid taxels removed. They are **domain-specific proxies**:
`H_sim(z_real)` predicts simulation targets and `H_real(z_sim)` predicts measured
real targets, not equality between the two centroid definitions. Targets are
derived from observations, detached from autograd. A centroid loss is valid only
when both observations have contact and a nonzero centroid mass. It is never
masked by the model's own contact prediction.

Activation is the mean over valid taxels of
`sigmoid((magnitude-threshold)/softness)`. It is an activation proxy, not measured
surface area. Defaults are initial values requiring calibration from **training**
background/repeated-contact recordings:

| Domain | Contact criterion | Taxel activation threshold | Softness |
|---|---|---:|---:|
| real | module force norm > 0.1 N | 0.01 N | 0.002 N |
| sim | maximum valid depth > 1e-6 m | 1e-6 m | 2e-7 m |

All six values are configurable in `loss.physics`. `real_normal_mode=auto` uses
the compression Z channel for `sdk_compression_positive`, and the dot product
with taxel normals for calibrated `sensor_local` force vectors. Explicit modes
are `compression_z` and `sensor_normal`; `real_normal_sign` is +1 or -1. Do not
rotate SDK compression-positive feature triples as if they were geometric force
vectors. Module-force targets retain the dataset's audited convention and are
scaled by per-axis training RMS. Centroid coordinates use original xyz in meters,
independently of the encoder's positional scaling.

Maximum depth and force trends are not cross-domain objectives in this version.
The default simulation history remains one native replay frame.

## Candidate graph and sampling

`pairing.top_k=3` is a maximum, not a requirement to fill three positives.
Candidates originate from the upstream current/previous-joint-state matcher,
within the same episode replay (and therefore the same recorded object/setup).
This repository imports the matcher's distances; it does not rerun joint-space
nearest-neighbour search without the upstream joint records.

The importer accepts flat ranked rows, preserves each real packet exactly once,
and stores these optional v2 fields:

| Field | Shape | Meaning |
|---|---|---|
| `candidate_sim_index` | `[T,K_export]` | Original replay row, -1 for padding |
| `candidate_distance` | `[T,K_export]` | Nonnegative upstream state distance; ignored in padding |
| `candidate_valid` | `[T,K_export]` | Boolean candidate/padding mask |
| `sim_bank_time_s` | `[S]` | Strictly increasing native replay times |
| `sim_bank_depth_m` | `[S,N]` | Original simulation taxel depths |
| `sim_bank_force_N` | `[S,3]` | Original simulation module forces |
| `sim_bank_force_raw_sensor_N` | `[S,3]` | Signed forces required for SDK convention |

Rank-0 `sim_depth_m`, `sim_force_N`, `pair_sim_index`, and `pair_distance` remain
available to existing consumers. Multi-positive training never assembles sim
history by concatenating these independently retrieved rank-0 rows. It uses
contiguous windows ending at each candidate in the original bank, rejects
incomplete histories and gaps, and retains the measured real packet history.

The training defaults are `distance_threshold=0.25`, `distance_sigma=0.05`, and
`require_contact_match=true`. Candidates are sorted by distance, screened for
valid history, distance and observed contact agreement, then truncated to top-k.
If no candidate is trustworthy, the real window and one native sim window still
participate in self reconstruction, with zero cross-domain loss for that anchor.
Anchors without any complete candidate history are excluded from the dataset.

A batch contains real anchors and a deduplicated simulation pool. The graph is
rectangular and explicitly stores edges; neighbourhood overlap never merges
real anchors into equivalence classes. In each direction,

```
w_ij = softmax_j(-distance_ij**2 / (2*distance_sigma**2)) over positive edges
L_i  = -sum_j(w_ij * log_softmax(similarity_i / temperature)_j)
```

Reverse weights are recomputed from the **transposed unnormalized log weights**.
Physics uses these same forward/reverse weights and renormalizes after each
term's validity mask. Each usable anchor is weighted equally regardless of k.

Every positive is allowed in its contrastive denominator. Known exported
candidates omitted by screening/truncation are not used as negatives when they
appear in the pool. The configured overlap/background/identical-input filters
also remove ambiguous negatives through the candidate graph, without adding
extra positives. An anchor needs both positives and usable negatives for
InfoNCE; otherwise it contributes a differentiable zero. Physics can still be
supervised without negatives.

Split the source episodes **before** matching/importing. The existing group,
location, stimulus and calibration leakage checks still apply. Reusing the same
hashed simulation source across splits is additionally rejected. Normalization
uses real observations and original simulation banks from `align_train` only.

## Running

First rerun the upstream state matcher with enough ranks (at least three to
actually supply three neighbours). Merely setting this trainer's top-k cannot
recover neighbours discarded by a previous top-1 export. A larger export can
also supply replacements after history/contact filtering.

```bash
PYTHONPATH=src python scripts/import_state_pseudopairs.py \
  --manifest /path/to/original/manifest.json \
  --pseudopairs-root /path/to/ranked-pairs \
  --simulation-root /path/to/simulation \
  --out data/statepairs_multi \
  --top-k 3

PYTHONPATH=src python -m tacdex validate --manifest data/statepairs_multi/manifest.json

PYTHONPATH=src python -m tacdex pretrain \
  --manifest data/statepairs_multi/manifest.json \
  --config configs/multi_pretrain.json \
  --out runs/statepairs_multi/alignment \
  --device auto
```

Use fresh output directories. The conversion report records actual candidate
counts, which may be below the configured cap. The run saves effective pairing,
physics and model defaults in its config/checkpoint. TensorBoard is optional;
enable `tensorboard` after installing the `monitor` extra.

Metrics include separate self-reconstruction paths, each physics component and
direction, centroid error (mm), activation MAE, force MAE (N), centroid-valid
anchor fractions, positive counts, negative counts, eligible anchor fractions,
weighted positive cosine, and alignment minus target entropy. Simulation latent
statistics describe the batch-deduplicated candidate pool, whose size differs
from the real-anchor pool. Losses are averaged per batch and epoch summaries are
weighted by the number of real anchors. Compare fixed physical validation
metrics and reconstruction quality when tuning lambdas; totals with different
weights or candidate definitions are not directly comparable.

The older `diagnose_pretrain.py` and `check_paired_infonce.py` reports assume
one-to-one dense reconstruction. Use the multi-positive checker described below
for the new mode; their historical reports are preserved.

```bash
PYTHONPATH=src python scripts/check_multipositive.py \
  --manifest data/statepairs_multi/manifest.json \
  --config configs/multi_pretrain.json \
  --out /tmp/multi_check.json
```
