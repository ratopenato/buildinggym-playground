# BuildingGym
![pypi](https://pypi-camo.freetls.fastly.net/49eddcb8b6dd234c39f1459da9dcc601043be0a7/68747470733a2f2f696d672e736869656c64732e696f2f707970692f762f77616e6462) ![License](https://img.shields.io/badge/license-MIT-blue)

<img src="docs\README_images\pytorch_logo.png" width="10%" > <img src="https://raw.githubusercontent.com/Farama-Foundation/Gymnasium/main/gymnasium-text.png" width="13%" >

> ## 📢 Announcement  
> We keep updating our project🚀.
> If you like this project, consider giving it a **star** 🌟 and clicking **watch** 👀 to keep up with the latest updates and improvements. Your support means a lot!



## Introduction
🔥 BuildingGym is a project that provides an API to easily train reinforcement learning control algorithm for all EnergyPlus environment, and includes implementations of common reinforcement learning algorithm: Policy gradient, DQN, A2C, A3C, and more. Below is the structure for ```BuildingGym```

🎓 BuildingGym is free for students, educators, and academic researchers.

<!-- <p align="center"> -->
<!-- <img src="docs\README_images\Package structure.png" width="66%" > -->
<!-- </p> -->

## Features
- 😏 Applied to all user-defined EnergyPlus model
- ❤️ Easy implement for common RL algorithms
- 💥 Include common RL algorithms
- 😆 Auto-select the best model
- 😋 Track and visualize all the training process
- 😃 Applied to common control problem, e.g. demand respond, energy saving etc.

## Preparation
Please install this package with python=3.11 and follow Installation guide.docx.

If `pip` cannot find `energyplus-core` on PyPI/TestPyPI, install the repo requirements files directly. They pin `energyplus-core` to the matching Git tag used by the upstream packages:

```sh
python -m pip install -r requirements4.txt
python -m pip install -r requirements3.txt
```

The `energyplus-core` dependency is currently sourced from:

```sh
energyplus-core @ git+https://github.com/SGHVAIC/EnergyPlus-Core-Python@v0.1.0.alpha0
```

On Apple Silicon macOS, building `energyplus-core` from source may fail inside
the vendored EnergyPlus/Kiva C++ code. In that case, install official
EnergyPlus 23.2 separately, point `ENERGYPLUS_ROOT` at that install directory,
and use the Mac-specific requirement files that skip the failing wheel build:

```sh
export ENERGYPLUS_ROOT="/Applications/EnergyPlus-23-2-0"
python -m pip install --no-deps -r requirements4-macos-arm64.txt
python -m pip install --no-deps -r requirements3-macos-arm64.txt
```

This repository includes a local compatibility shim so that
`from energyplus.core import pyenergyplus` resolves against the official
EnergyPlus installation.

Please note the supported EnergyPlus model file is v23.2. For model in other version, please convert to 23.2. See [here](https://bigladdersoftware.com/epx/docs/9-4/tips-and-tricks-using-energyplus/converting-older-version-energyplus-files.html) for help

## Dynamic-Target Benchmark
This repository now includes a frozen benchmark workflow for the BuildingGym paper's dynamic-target cooling-load experiment. The benchmark keeps the environment definition fixed and separates training, deterministic evaluation, checkpoint audit, and paper-style plotting.

The benchmark entry points are:

```sh
python train_dqn_dynamic.py --tag my-benchmark-run
python train_ppo_dynamic.py --tag my-benchmark-run --profile stable_benchmark
python eval_dqn_dynamic.py --tag my-benchmark-run --top-k 5
python eval_ppo_dynamic.py --tag my-benchmark-run --top-k 5
python plot_dynamic_target_benchmark.py --tag my-benchmark-run
```

Or run the end-to-end pipeline with:

```sh
make benchmark-dynamic TAG=my-benchmark-run PPO_PROFILE=stable_benchmark TOP_K=5
```

Optional epoch overrides are available through the Makefile:

```sh
make benchmark-dynamic TAG=my-benchmark-run DQN_TOTAL_EPOCH=200 PPO_TOTAL_EPOCH=80
```

All benchmark outputs are written under:

```text
benchmark_outputs/dynamic_target/<tag>/
```

That bundle includes:

- `runs/`
- `checkpoints/`
- `evaluations/`
- `figures/`
- `metrics/`
- `manifests/`

The frozen benchmark contract, paper-style metric definitions, and PPO tuning boundary are documented in [docs/dynamic_target_benchmark.md](docs/dynamic_target_benchmark.md).

## License
[MIT license](https://github.com/wandb/wandb/blob/main/LICENSE)

## Acknowledgement
The EnergyPlus model in showcase refers to [Large Office](https://bitbucket.org/sbslab-zuo/bem-cbecs/get/LargeOffice.zip) model in project of [Building Energy Models for Commercial Buildings Based on CBECS Data](https://www.colorado.edu/lab/sbs/BEM)

## Citation
Please cite our paper:
<pre><code class="language-bibtex">
@article{dai2025buildinggym,
  title={BuildingGym: An open-source toolbox for AI-based building energy management using reinforcement learning},
  author={Dai, Xilei and Chen, Ruotian and Guan, Songze and Li, Wen-Tai and Yuen, Chau},
  Journal={Building Simulation},
  pages={1--19},
  year={2025},
  organization={Springer}
}
 </code></pre>
