# CPU spectral neural baselines

S11 uses the [Stage 1 reference data](stage1-datasets.md) and [sampling plan](../project/sampling-plan.md). The [model manifest](../../research/contracts/stage1-models.json) identifies the three private trials. These are learned operators on the restricted manufactured input spaces. They use known input spectra and homogeneous boundary bases. This inductive bias limits generalisation claims. The earlier Poisson DeepONet pilot remains separate.

## Model and preprocessing

[Prediction](../../src/scientific_solvers/_spectral_torch.py) uses a shared scalar-input network per family with two tanh hidden layers of width 32. The output is one real number or a pair for a complex multiplier. All parameters, grids and arithmetic use CPU float64. The network learns the response to each input mode from the labelled fields. There is no analytic response function in the forward pass.

* Poisson uses the two physical forcing coefficients divided by 20. The network receives the logarithm of conductivity times the spatial eigenvalue divided by 20. Multiply the input modes by the learned scalar.
* Heat uses the two initial sine amplitudes. For each mode the argument z is the product of diffusivity, physical eigenvalue and time. Multiply that initial amplitude by 1 + z times the learned response.
* For both rectangles evaluate the sine basis at physical P1 vertices, set the boundary fluctuations to zero and add the given constant trace. The eigenvalues include the inverse squared width.
* Transport decomposes the supplied initial profile into three sine and cosine pairs. For mode m the argument z is m times signed speed times time divided by the period. Apply a learned complex multiplier with real part 1 + z times the first channel and imaginary part z times the second. Integrate the resulting basis on each physical cell. The additive third mode has zero amplitude throughout training. Its shifted response therefore depends on extrapolation of the shared network.

The fixed input transforms above are versioned by `spectral-response-v1`. Every checkpoint binds the training statistics. The optimization uses dimensionless physical relative errors directly. No fitted input or target standardization is applied. Only the two transient networks have time arguments. They preserve the initial trace by construction.

## Training and selection

The [launcher](../../scripts/stage1_train.py) mounts only the family training and validation directories plus the completion record read-only. The [trial](../../scripts/stage1_trial.py) verifies the source digest and ordered group memberships, and runs a single seeded CPU stream with one intra-op thread. The first update measures cost before the remaining 1999. Stop on budget or integrity failure. Keep failed attempts. A fresh processor invocation reloads the winning state with no data mount. Use new private destinations for a replay under a recorded compute allocation.

```sh
set -e
for family in poisson heat transport; do
    dest=".local/s11-replay-$family"
    PYTHONPATH=src /usr/bin/time -v timeout 1800s python -B scripts/stage1_train.py "$family" --output "$dest"
    PYTHONPATH=src python -B scripts/stage1_train.py "$family" --output "$dest" --reload
done
```

Adam uses learning rate 0.003, batch size 16 sampled with replacement from 128 training groups, CPU seed 20261215. Optimize mean relative squared spatial error against the numerical field, weighted by normalized trapezoidal checkpoint weights (1/8, 1/4, 3/8, 1/4). Use physical P1 or P0 mass products. For basis B, coefficient vector c, mass matrix M and label y, compute the numerator using the expansion of the squared M-norm of Bc minus y. This allows caching B-transpose M B and B-transpose M y. Stop on a norm at or below 1e-12. Clamp only negative squared roundoff within 1e-12.

At step zero and every 100 steps compute relative spatial L2 against the 32 numerical validation labels. Take each trajectory's maximum over the positive times. Select the earliest minimum of the unweighted case mean. This selects model state and does not estimate final accuracy. Continuous analytic comparisons and correction belong to S13. Calibration and final evaluation remain excluded.

Each directory has a configuration, first-batch probe, validation history, selected checkpoint with weights, optimizer and RNG, one validation query and its saved output, resource report and wall record. The example uses no target values. Reload tolerance is 1e-12 absolute with zero relative tolerance. Check checkpoint hashes against the trusted manifest before loading. See the [baseline interface](../../src/scientific_solvers/_spectral_torch.py) for the shapes of the detached prediction.

```python
import json
from pathlib import Path
import torch
from scientific_solvers import _spectral_torch as op

bundle = json.loads(Path("research/contracts/stage1-models.json").read_bytes())
entry = bundle["trials"]["heat"]
model, metadata = op.load_model(
    Path(".local") / entry["id"] / "selected.pt",
    entry["model_sha256"], "heat", bundle["dataset_sha256"],
)
p = dict(A=1.0, beta=0.1, L=1.0, b=0.0, kappa=0.05)
points = torch.tensor([[0.0, 0.5], [0.5, 0.5]], dtype=torch.float64, device="cpu")
values = op.predict("heat", model, p, points, [0.0, 0.125, 0.25])
```
