# Thermodynamic Self-Assembling Graph Network

![Sparse teal network rewiring around a bright amber node](assets/tsagn-banner.webp)

A Python research library for zero-backpropagation online learning, sparse graph rewiring, and local prediction. The default engine uses only the Python standard library. NumPy acceleration and plotting are optional.

[Chaos benchmark data](results/chaos_metrics.csv) · [V3 equations and results](V3.md) · [V2 equations and results](V2.md) · [V1 equations](MODEL.md) · [V1 notebook in Colab](https://colab.research.google.com/github/AaronGrace978/zero-backpropagation-AI-algorithm/blob/main/TSAGN.ipynb) · [Citation](CITATION.cff)

## V3 eight-seed results

| Model | Linear late MSE | Hierarchical late MSE | Carrier late MSE |
|---|---:|---:|---:|
| TSAGN v3 | **0.00570** | **0.03357** | **0.00517** |
| No phase | 0.00570 | 0.03304 | 0.20593 |
| No mitosis | 0.00570 | 0.39200 | 0.00508 |
| No multihop (v2) | 0.00620 | 0.39619 | 0.22066 |
| Raw-only v3 | 0.00570 | 0.39028 | 0.00517 |
| Dense stencil | 0.04433 | 0.35424 | 0.20248 |
| Frozen | 0.00570 | 0.47409 | 0.34978 |

![Readout error across three regimes and carrier-site frequency converging to 0.11 radians per transition](assets/v3_adaptation.png)

## Cinder sandbox

[Cinder](cinder/) is a standalone falling-sand sandbox using Rust, WebAssembly, and WebGL2. The compiled browser build is in [`cinder/web`](cinder/web/).

## Quickstart library usage

Run `python -m pip install -e .` from the checkout.

```python
from tsagn import TSAGN
model = TSAGN(sites=512, probes=64, seed=17)
out = model.step([0.0] * 512)
print(out.forecast[:4], out.stats)
model.save("tsagn.npz")
```

Each `step(x_t)` scores the previous prediction against the observed frame and returns a forecast for the next frame. Pass a finite vector of `sites` real values in `[-1, 1]`. `out.friction` and `out.surprise` report per-site feedback for the prediction just scored. Both are zero on the first call. `out.stats` reports live nodes, active edges, and this tick's events. To supply a locally observed phase reference, pass `carrier=` with one normalized quadrature pair per site.

Resume with `TSAGN.load("tsagn.npz")`. The versioned archive keeps the previous frame, publication buffer, active trials, topology, and phase state. Saving and loading on the same backend preserves the continuation exactly. The format uses a UTF-8 JSON state record in a pickle-free `uint8` NPY member inside the NPZ archive. Install `.[numpy]` and select `backend="numpy"` for the vectorized v3 engine.

## Mackey–Glass delay shift

![Prediction error and the number of live delayed forecast bonds over the Mackey–Glass delay shift](assets/chaos_adaptation.png)

Eight matched seeds (17–24), 32 independent simulated channels, and 1,000 scored transitions per seed. Each model observes the current frame and the measured 17- and 30-unit lag taps, for 96 sites and 64 candidates per site. The hidden delay changes at transition 500 while the continuous state and history persist. The generator integrates `dx/dt = 0.2·x(t−τ)/(1+x(t−τ)^10) − 0.1·x(t)` with RK4 substeps of 0.1 time units and interpolated delayed values. After 800 warm-up units, it samples once per unit and normalizes using `tanh(2.8·(x−1))`.

The table measures one-step prediction on current channels. Values are mean MSE ± sample SD across seeds. The initial v3 thresholds produced no sustained bonds on this smooth signal. The graph variants use `threshold_scale=0.05`, chosen from runs on separate seeds 5 and 11, to scale attachment, bond utility, and heat thresholds together. The public constructor keeps the v3 defaults.

| Model | Pre (last 100) | Shock (first 20) | Late (last 100) |
|---|---:|---:|---:|
| TSAGN | 0.002321 ± 0.000195 | 0.004857 ± 0.001319 | 0.002865 ± 0.000198 |
| No phase | 0.002330 ± 0.000115 | 0.004531 ± 0.000653 | 0.002760 ± 0.000189 |
| No mitosis | 0.002376 ± 0.000187 | 0.004726 ± 0.000966 | 0.002949 ± 0.000215 |
| Dense stencil NLMS | 0.008423 ± 0.000513 | 0.027503 ± 0.002510 | 0.015282 ± 0.001110 |
| Frozen | 0.002321 ± 0.000195 | 0.020280 ± 0.009992 | 0.022914 ± 0.004729 |
| Persistence | 0.005091 ± 0.000046 | 0.003463 ± 0.000366 | 0.003852 ± 0.000091 |

TSAGN averaged **93.8 active delayed forecast bonds** in the final 100 ticks, up from **76.4** before the switch. A live own-stream lag-30 bond appeared on **4.4%** of current sites late in the run, so the topology changes describe rewiring without widespread identification of the true delay. Persistence had the lowest immediate shock error. The no-phase ablation had the lowest late error.

```sh
python -m pip install -e '.[experiments]'
python -m unittest -v
python -u benchmark_chaos.py --csv results/chaos_metrics.csv --plot assets/chaos_adaptation.png
```

[Per-transition chaos CSV](results/chaos_metrics.csv) · [V3 per-transition CSV](results/v3_metrics.csv)

## Run v3

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python -m pip install matplotlib
python -u benchmark_v3.py --csv results/v3_metrics.csv --plot assets/v3_adaptation.png
```

Matplotlib is only needed with `--plot`. A port contributes $w_{ij}\cos(\phi_j-\phi_i)m_{ij}$, where $m_{ij}$ is the current sensor value or the sender's previous-tick forecast. A mutant can add one product of two channels, and phase tracking damps to zero frequency when it detects no coherent carrier.

## Run v2

```sh
python -m pip install -r requirements.txt
python -u benchmark_v2.py --csv results/v2_metrics.csv
python -m unittest -v
```

The v2 benchmark compares the full model, two ablations, and two baselines across eight matched seeds with 64 candidate neighbors per site. It reports recovery after a hidden support switch and a change from a linear rule to a bilinear one.

## Run v1

```sh
python -m pip install -r requirements.txt
python -u tsagn.py
python tsagn.py --runs 8 --csv metrics.csv
python -m unittest -v
```

The script uses NumPy and the Python standard library. It starts with 512 isolated nodes. Use `--sites 1000` for a larger pool, `--flip 170` to move the rule switch, and `--graph-only` to run just the graph. Open the v1 notebook in Colab using the link above, then choose **Runtime → Run all**. The notebook embeds the engine and uses Colab's existing NumPy installation.

## V1 benchmark

On a periodic ring of $S$ sensors, the environment generates the next frame by

$$
x_{i,t+1}=0.12x_{i,t}+0.70x_{(i+\delta_t)\bmod S,t}+\xi_{i,t},
\qquad
\xi_{i,t}\in\{-0.18,+0.18\}
$$

The independent innovations take either sign with probability $1/2$. The hidden offset changes from $-1$ to $+2$ at transition 300 of 600 by default. Each learner can use the fixed local probe offsets $-3,-2,-1,+1,+2,+3$. The graph must discover which ports to bond and caps live incoming edges at two per node. The simulator reveals the next frame only after forecasts for that transition are committed. It supplies neither the offset nor the switch time to the adaptive learners. The frozen control uses the graph's parameters immediately before the switch and stops updating them.

The terminal shows the MSE across transitions in each displayed window. Topology columns are snapshots after the last transition shown. Density is directed live edges divided by $N(N-1)$ for $N$ live nodes. `+E` and `-E` count ordinary attachment and cooling events. Splits and retirements also change the edge count, and their events are accounted for separately. `old→new` shows the fraction of incumbent edges pointing to the old and new offsets. The CSV contains unsmoothed per-transition errors, topology, edge and lineage event counts, and mean bond-weighted phase cosine. Every model gets the same environment trajectory within each seed. Pre-switch frozen scores reuse the graph's scores because both states are identical up to the boundary.

## V1 measured adaptation

Seed 17, with 512 initial nodes. Counts and offset shares come from the CSV.

| Transition | Graph MSE | Nodes | Edges | Density | Old offset | New offset |
|---:|---:|---:|---:|---:|---:|---:|
| 299 | 0.03934 | 554 | 963 | 0.314% | 57.3% | 7.8% |
| 300 | 0.11089 | 605 | 1,036 | 0.284% | 56.1% | 8.8% |
| 325 | 0.05128 | 777 | 1,436 | 0.238% | 24.7% | 44.0% |
| 350 | 0.04222 | 519 | 923 | 0.343% | 8.7% | 55.9% |
| 599 | 0.03788 | 541 | 945 | 0.323% | 8.8% | 57.3% |

The graph reached 883 live nodes and 1,659 edges at separate post-switch peaks. During the burst, node count grew fast enough for density to fall while edge count rose. Prediction error returned near its pre-switch level as the new driving offset became the most frequently bonded. Some splitting and edge turnover persist during each stable regime because the observations contain noise.

| Model | Pre-switch MSE | First 20 transitions after switch | Final 100 transitions |
|---|---:|---:|---:|
| Full graph | 0.04020 ± 0.00011 | 0.07992 ± 0.00179 | 0.04017 ± 0.00009 |
| Graph with no mitosis | 0.04017 ± 0.00011 | 0.07981 ± 0.00184 | 0.04015 ± 0.00009 |
| Graph with no phase coupling or phase gate | 0.04018 ± 0.00011 | 0.07986 ± 0.00185 | 0.04016 ± 0.00009 |
| Fixed-stencil online NLMS | 0.03775 ± 0.00009 | 0.07839 ± 0.00087 | 0.03776 ± 0.00006 |
| Self-only online NLMS | 0.07883 ± 0.00055 | 0.07872 ± 0.00196 | 0.07940 ± 0.00030 |
| Frozen graph | 0.04020 ± 0.00011 | 0.11223 ± 0.00219 | 0.11246 ± 0.00175 |
| Persistence | 0.10536 ± 0.00080 | 0.10574 ± 0.00195 | 0.10558 ± 0.00056 |
| Oracle expected error | 0.03240 | 0.03240 | 0.03240 |

Each entry is the mean and sample SD of per-seed MSE across seeds 17–24. The pre-switch window is the last 100 transitions before the flip. The oracle knows the current linear rule and incurs the innovation variance $0.18^2$.

The prototype demonstrates online recovery and sparse rewiring for this stochastic linear ring. Fixed-stencil NLMS achieved lower MSE in all three reported windows. The mitosis and phase ablations show no forecasting advantage for those mechanisms on this task. These comparisons use a single benchmark family, a given probe neighborhood, and fixed hyperparameters. The architecture uses established ingredients including normalized LMS, oscillator coupling, and online structure selection. Its empirical scope here is the behavior of their combination.
