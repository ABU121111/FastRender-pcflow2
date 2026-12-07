# PCFlow internal LCPL adaptation

## Sources and choices

- Paper v1: https://arxiv.org/abs/2608.10544v1 — Eqs. 4–8, 12–14, 18,
  section 4.1 and supplementary Table 6.
- Official implementation: https://github.com/aiimaginglab/PCFlow at
  `2028210a4252a088891744e35a6e47778c1d7266`.
- `third_party/PCFlow/` contains the referenced loss and feature-extractor
  source excerpts with their MIT license. These excerpts support formula tests
  and auditing; they are not a standalone copy of the official training project.

Phase 1 uses the original Large endpoint latent MSE, with no PCFlow terms.
Phase 2 uses LCFM + internal LCPL. This follows the requested revision: restore
the original Large phase 1 and change only the phase-2 objective.
No gradient projection/alignment is implemented. No external VGG/LPIPS/DISTS loss,
direct RGB L1, image-gradient loss, or additional GT endpoint-MSE term is added.
The existing frozen Wan VAE/text encoder, full DiT optimization, reference anchor,
text conditioning, data split, learning rates and global batch remain in use.
PCFlow's alternative autoencoder, encoder finetuning, backbone, EMA optimizer
weights, degradation/noise pipeline and epoch schedule are not adopted.

## LCFM and progress

Phase 1 samples p=0 with probability .5 and otherwise p~Uniform[0,1), exactly
as in the original Large code. Its loss is (1-p)*masked endpoint latent MSE.

Phase 2 samples `p ~ Uniform[0, 0.95)` independently per GPU local batch.
Every microbatch split of that local batch shares the same p.
The original `endpoint_probability=1` full-stage restriction is not retained:
fixed p=0 would make the paper's LCPL coefficient zero for every update.

With sigma_min=1e-5, z0=proxy latent, z1=target latent:

```
z(p) = p*z1 + [1-(1-sigma_min)*p]*z0
u(p) = -0.66 * WanVelocity(z(p), timestep=1000*0.66*(1-p))
e = end of the single K=1 segment, i.e. e=1
q = p + 0.05
f = z(p) + (e-p)*u(p)
f_teacher = stopgrad(z(q)+(e-q)*u(q)) if q < e
            stopgrad(z(e))             otherwise
LCFM = masked_MSE(f, f_teacher) + 0.001*masked_MSE(u(p), stopgrad(u(q)))
```

The negative scale converts Wan's native reversed-time velocity into dz/dp.
The teacher state z(q) comes from the same GT interpolation, not a student Euler
step. Teacher inference uses the current online weights without gradients,
matching the official loss; no separately updated EMA teacher is introduced.
The official left-sided segment convention is retained at exact boundaries.
The clean-path target when crossing a boundary follows the author's implementation.
For K=1 the same loss compares predictions at p and p+0.05 toward e=1; K=1
does not remove the two-time endpoint or velocity consistency terms.

MSE excludes the fixed first latent and fractionally weights the last latent
according to its real, unpadded RGB-frame coverage. Both f and teacher f use the
same fixed first-frame reference.

## Internal LCPL: decoder layer alignment

The five feature taps map to the original paper as follows:

| PCFlow level | Wan2.2 VAE implementation | Unnormalized weight |
|---|---|---|
| mid_block | output of decoder.middle | 1 |
| up_block_0 | output of decoder.upsamples[0] | 0.5 |
| up_block_1 | output of decoder.upsamples[1] | 0.25 |
| up_block_2 | output of decoder.upsamples[2] | 0.125 |
| conv_out | decoder.head output, unpatchified to RGB | 1 |

Wan's fourth up block does not upsample; its output is included on the path to
the final RGB tap rather than assigned an extra level. All weights are divided
by their sum, 2.875. Features are tapped in the native decoder computation; there
are no learned projection heads, cross-layer matching, interpolation between
feature resolutions, or spatial binary masks.

Each feature channel is independently standardized using its own spatial mean
and population variance (epsilon=1e-10). This is performed per video frame,
matching the official NCHW normalization without mixing time or videos:

```
normalized_phi = (phi - mean_HW(phi)) / sqrt(var_HW(phi) + 1e-10)
LCPL = sum_l normalized_weight[l] * MSE(normalized_phi_l(f),
                                       stopgrad(normalized_phi_l(f_teacher)))
```

The final RGB feature is taken **before clamp**, as in the official feature
extractor. The teacher path has no gradient; the frozen decoder's student path
still backpropagates to predicted latents and DiT weights.

### Video memory adaptation

LCFM supervises all real latent tokens. LCPL uses a shared random contiguous
window of up to five latent tokens for each student/teacher video pair.
Causal prefix chunks initialize each branch independently under no-grad.
Within the selected window, student caches remain attached: gradients through
earlier selected chunks are preserved. The whole student/teacher feature
comparison is checkpointed per chunk. This avoids retaining full-resolution
feature maps for an entire 158-frame video and avoids the previous host-memory
offload approach. Prefix truncation is an explicit video-memory approximation
to the image paper. No spatial resizing/cropping is introduced.

The fixed anchor frame contributes no LCPL. At every decoder temporal scale,
features are weighted by the number of real RGB frames they represent. Padding
is not counted as real supervision. Spatial feature normalization does not
couple valid and padded frames.

## Lambda and overall weighting

Paper Eq. 18 uses lambda_min=0, lambda_max=0.5, p_min=0.5:

```
lambda(p) = 0                  if p <= 0.5
            p - 0.5            if p > 0.5
loss = (1-p) * [LCFM + lambda(p)*LCPL]
```

The code's equivalent official form is `lambda_percep=1` times
`max(p-0.5,0)`. The outer `(1-p)` is our existing user-requested policy,
not an additional claim about the PCFlow paper. Only phase 2 has LCPL enabled; low-progress phase-2 samples have zero LCPL
by design of the paper's schedule. Phase 1 has no perceptual/consistency term.
Since sampled p <= .95, the largest sampled lambda is .45 rather than .5.

## Logs, evaluation, retention

`lcfm_loss`, `lcfm_endpoint_mse`, `lcfm_velocity_mse`,
`lcfm_velocity_weighted`, and `lcpl_weighted` already include the outer `(1-p)`.
`bridge_loss = lcfm_loss + lcpl_weighted` in phase 2. Phase 1 logs the original
`bridge_loss`, `bridge_source_loss` and `bridge_interior_loss`, with no LCPL fields.
`lcpl_raw` and each `lcpl_<level>` are unweighted feature errors; they are zero
when LCPL is skipped at lambda=0. Use `lcpl_active` when plotting averages.
`lcpl_lambda`, `student_progress`, `teacher_progress`, `segment_end` and
`supervised_rgb_frames_per_video` are metadata, not additional loss terms.

The paper uses K=3 for non-face tasks; at the user's request, this run uses K=1 to match one-step rendering.
Training/validation still use the short/full curriculum; first-stage model
construction dispatches directly to the unmodified original LargeBridge. Default validation
now integrates 1 Euler step, matching the single consistency segment; the
configuration and validation cases.json both record that count accurately.
Previous checkpoint retention is preserved: atomically save a complete new
checkpoint before dropping the old one; drop the short checkpoint only after
a full-stage checkpoint exists. All historical validation folders are retained.
