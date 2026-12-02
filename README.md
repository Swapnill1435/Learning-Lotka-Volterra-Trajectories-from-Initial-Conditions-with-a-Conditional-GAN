# Learning Lotka–Volterra Trajectories from Initial Conditions with a Conditional Generative Adversarial Network

This repository reproduces the simulation, conditional GAN, nearest-trajectory baseline, and results of the paper. Start with `results.json` to inspect the findings or `experiment.py` to follow the computation.

## Reproduce the experiment

Use Python 3.12 in a virtual environment. From this directory run:

```sh
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate.bat` in Windows Command Prompt, or `source .venv/bin/activate` on macOS/Linux. Then run:

```sh
python -m pip install -r requirements.txt
python solver_audit.py
python experiment.py
```

Both scripts write alongside their source and replace the corresponding output files. Use an extracted copy to retain the distributed results. Training uses CPU, one PyTorch thread, and deterministic operations. The reference run used Python 3.12.2 and PyTorch 2.6.0+cu124 on CPU. Differences in numerical libraries or platforms can affect training.

## Where to find each result

| Paper item | File | Contents |
|---|---|---|
| Table 1 | solver_audit.py, solver.csv | Euler and RK4 step-refinement audit |
| Table 2 | results.json | Per-channel RMSE, retained epoch, fraction of negative scalar predictions |
| Table 3 | results.json | Period and lag MAE, valid sample counts, regime accuracy |
| Table 4 | results.json | Four amplitude-bin counts and entropy in nats |
| Figures 1 and 2 | reference_200.png, reference_500.png | Simulator trajectories starting at (40, 9) |
| Figure 3 | test_example.png | First test condition, seed 11, and retrieval prediction |
| Figure 4 | coverage.png | Reference and predicted amplitude counts |
| Dataset and split | reference.npz | Initial states, reference arrays, time grid, and split indices |
| Held-out predictions | prediction_11.npy, prediction_22.npy, prediction_33.npy | One array per seed, ordered by the saved test indices |
| Trained generators | generator_11.pt, generator_22.pt | Bundled checkpoints for seeds 11 and 22. Running experiment.py also writes generator_33.pt |

## Experimental design

The fixed parameters are alpha=0.1, beta=0.02, delta=0.01 and gamma=0.1. Data seed 210 samples 384 initial states. Complete trajectories split into 256 training, 64 validation and 64 test examples. Each target has shape (101, 2), with columns prey and predator. The times are 0, 2, ..., 200. RK4 uses step 0.1. Means and standard deviations for conditions and target channels are computed from the training set.

The generator widths are 10–128–256–202. The discriminator widths are 204–128–64–1. Three seeds train for 120 epochs with Adam, batch size 32. The generator loss combines adversarial loss with 20 times the mean absolute reconstruction error in standardized units. The test set uses one latent draw per condition. The retrieval baseline chooses the nearest training condition in standardized initial-state space.

## Reading the data without retraining

```python
import numpy as np

with np.load("reference.npz") as data:
    idx = data["test"][0]
    initial_state = data["conditions"][idx]
    reference = data["trajectories"][idx]
    time = data["time"]
prediction = np.load("prediction_11.npy")[0]
print(initial_state, reference.shape, prediction.shape)
```

The nearest-trajectory baseline achieved prey/predator RMSE of 1.403/0.690. The three GAN runs covered all four regimes, with RMSE ranges of 1.451–1.603 for prey and 0.715–0.825 for predators. The reported coverage concerns variation across initial states. The experiment uses simulated data throughout.
