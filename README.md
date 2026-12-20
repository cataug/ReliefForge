<div align="center">

# ReliefForge

### Geometry-Aware Surface Segmentation and Multi-Objective Profile Reconstruction for Industrial Metrology

**From surface topography to geometrically interpretable measurements**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![SciPy](https://img.shields.io/badge/SciPy-Optimization-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)](https://scipy.org/)
[![CUDA](https://img.shields.io/badge/CUDA-Accelerated-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-zone)

[![Research](https://img.shields.io/badge/Status-Research%20Software-17365D?style=flat-square)](#research-scope)
[![Version](https://img.shields.io/badge/Research%20Series-6.0-00897B?style=flat-square)](ReliefForge_6_0/)
[![Experiments](https://img.shields.io/badge/Experimental%20Protocol-E01%E2%80%93E40-6A4C93?style=flat-square)](#experimental-protocol)
[![Models](https://img.shields.io/badge/Neural%20Training%20Runs-60-DB6D28?style=flat-square)](#deep-learning-benchmarks)

[**Overview**](#overview) ·
[**Methodology**](#methodology) ·
[**Results**](#experimental-results) ·
[**Datasets**](#datasets) ·
[**Getting Started**](#getting-started) ·
[**Visualizations**](#visualizations) ·
[**Repository**](#repository-structure)

</div>

---

## Overview

ReliefForge is a research framework for the detection, segmentation, reconstruction, and quantitative analysis of industrial surface features.

The project investigates how accurately material-removal regions can be identified from measured surface topography, how their geometry can be represented using compact mathematical models, and how uncertainty in segmentation propagates into downstream measurements.

A central research question motivates the framework.

> **How reliably can a surface feature be measured when its boundaries, reference surface, and mathematical representation are all uncertain?**

ReliefForge brings together classical computer vision, mathematical morphology, deep learning, numerical approximation, multi-objective optimization, and statistical evaluation within a common experimental framework.

The repository preserves multiple generations of the methodology, including exploratory experiments, unsuccessful configurations, ablation studies, statistical audits, and consolidated results.

---

## Research at a Glance

| Component | Experimental scope |
|---|---:|
| Real surface height maps | 350 |
| Laser-processed titanium maps | 34 |
| Independent laser-processed specimens | 17 |
| EDM titanium maps | 12 |
| Micro-Topo height maps | 304 |
| Micro-Topo RGB images | 304 |
| Annotated VISION Groove images | 99 |
| Synthetic surface simulations | 10,000 |
| Artificial features injected into real backgrounds | 3,000 |
| Neural architectures | 10 |
| Neural training runs | 60 |
| Segmentation variants in the consolidated Ti benchmark | 17 |
| Experimental protocol | E01–E40 |

The counts describe different experimental populations. Repeated measurements, synthetic realizations, surface sections, and training seeds have different statistical roles.

---

## Why ReliefForge?

Industrial inspection frequently requires measurements beyond the presence or absence of a surface defect.

For laser machining, surface texturing, and precision manufacturing, the relevant quantities include:

- Groove width and depth
- Cross-sectional area
- Boundary position
- Surface deviation
- Material-removal geometry
- Profile reconstruction error
- Stability of approximation coefficients
- Measurement uncertainty

A segmentation algorithm can produce a high overlap score while introducing substantial geometric errors.

Conversely, an accurate profile approximation may remain physically misleading when fitted to an incorrectly localized region.

ReliefForge explicitly investigates the interaction between these stages.

```mermaid
flowchart TD
    A["Measured surface topography"] --> B["Surface validation and preprocessing"]
    B --> C["Local reference surface estimation"]
    C --> D["Candidate groove detection"]
    D --> E["Geometry-aware segmentation"]
    E --> F["Boundary refinement"]
    F --> G["Cross-sectional profile extraction"]
    G --> H["Adaptive basis selection"]
    H --> I["Multi-objective optimization"]
    I --> J["Geometric measurements"]
    I --> K["Coefficient estimation"]
    F --> L["Boundary perturbation"]
    L --> M["Uncertainty propagation"]
    K --> M
    J --> N["Statistical evaluation"]
    M --> N

    style A fill:#17365D,color:#fff
    style E fill:#00796B,color:#fff
    style I fill:#6A4C93,color:#fff
    style M fill:#C56A22,color:#fff
    style N fill:#17365D,color:#fff
```

The diagram illustrates the research workflow. Individual experiments evaluate different subsets and combinations of these components.

---

## Methodology

### 1. Reference Surface Estimation

The measured topography is treated as a combination of an underlying reference surface, local depressions, and measurement disturbances.

$$
H(x,y)=B(x,y)-D(x,y)+\varepsilon(x,y)
$$

where

- $H$ is the measured height map,
- $B$ is the estimated reference surface,
- $D$ represents local surface depressions,
- $\varepsilon$ represents measurement noise and residual disturbances.

The estimated depression field is defined as

$$
\widehat{D}(x,y)=\max\left(0,\widehat{B}(x,y)-H(x,y)\right).
$$

The framework investigates alternative background estimators, including morphological closing, local smoothing, quantile-based filtering, and spline-based approximations.

Multi-scale processing accommodates variations in groove width, background curvature, and surface roughness.

A detected depression is treated as a candidate material-removal region. Its physical origin requires independent verification.

### 2. Geometry-Aware Segmentation

ReliefForge evaluates multiple strategies for localizing elongated surface depressions.

The segmentation pipeline includes:

- Multi-scale morphological processing
- Local noise normalization
- Adaptive thresholding
- Hysteresis-based region growing
- Connected-component analysis
- Geometric consistency filtering
- Longitudinal boundary regularization
- Dynamic programming
- Hybrid segmentation rules

The framework preserves invalid and unobserved surface measurements throughout processing.

| Mask value | Interpretation |
|---:|---|
| `0` | Background |
| `1` | Detected foreground |
| `255` | Unobserved or invalid measurement |

### 3. Consensus Segmentation

The consolidated research series evaluates a consensus strategy combining the ReliefForge 6.0 height-based detector with a local Otsu segmentation.

Let $M_{\mathrm{RF6}}$ denote the geometry-aware segmentation and $M_{\mathrm{local}}$ the local thresholding result.

The consensus mask is defined as

$$
M_{\mathrm{consensus}} =
M_{\mathrm{RF6}}
\cap
\delta^{(2)}(M_{\mathrm{local}})
$$

where $\delta^{(2)}$ denotes two iterations of binary morphological dilation.

The geometric detector provides the candidate support, while the local thresholding result provides an additional spatial consistency constraint.

This configuration achieved the highest observed interval IoU in the consolidated titanium-section benchmark.

### 4. Localized Profile Reconstruction

Profile approximation is performed within detected candidate regions.

For a groove bounded by $x_L$ and $x_R$, the normalized coordinate is

$$
u=\frac{x-x_L}{x_R-x_L}, \qquad u\in[0,1].
$$

The local depression profile is approximated using a selected basis family

$$
\widehat{d}(u)=\sum_{k=1}^{K}c_k\phi_k(u).
$$

The framework investigates the following representations.

| Representation | Characteristics |
|---|---|
| Polynomial | Compact global approximation |
| Chebyshev | Orthogonal polynomial representation |
| Legendre | Orthogonal coefficient analysis |
| Bernstein | Shape-constrained representation |
| B-spline | Local support and flexible approximation |
| PCA | Data-driven linear representation |
| Autoencoder | Learned nonlinear representation |
| Super-Gaussian | Parametric groove geometry |

The representation families are evaluated across different experimental generations.

Geometric constraints, regularization, and coefficient sensitivity are investigated alongside reconstruction accuracy.

### 5. Adaptive Basis Selection

Different groove geometries may require different levels of model flexibility.

ReliefForge evaluates candidate representations according to their ability to preserve the measured shape and relevant geometric quantities.

The experimental selection framework considers:

- Normalized reconstruction error
- Depth preservation
- Cross-sectional area preservation
- Profile smoothness
- Model complexity
- Sensitivity to perturbations

For the constrained selection experiments, relative depth and area errors are evaluated against a 10% tolerance.

$$
\frac{|\widehat{D}_{\max}-D_{\max}|}
{D_{\max}+\epsilon}\leq0.10
$$

$$
\frac{|\widehat{A}-A|}
{A+\epsilon}\leq0.10
$$

When no candidate satisfies the prescribed constraints, a fallback selection strategy is applied.

The feasibility rate is reported separately from the approximation error.

### 6. Multi-Objective Optimization

Profile reconstruction introduces competing objectives.

Increasing the number of coefficients may reduce reconstruction error while increasing sensitivity to measurement disturbances.

The multi-objective benchmark investigates the optimization problem

$$
\min_{\theta}
\begin{bmatrix}
\mathcal{L}_{\mathrm{shape}}(\theta)\\
\mathcal{L}_{\mathrm{geometry}}(\theta)\\
\mathcal{L}_{\mathrm{sensitivity}}(\theta)\\
\mathcal{L}_{\mathrm{complexity}}(\theta)
\end{bmatrix}.
$$

The decision variables include:

- Left and right boundary offsets
- Approximation family
- Basis order
- Regularization strength

The experimental framework supports scalarized optimization, evolutionary search, empirical Pareto-front analysis, and alternative solution-selection strategies.

The resulting trade-offs are evaluated within comparable profile and random-seed groups.

### 7. Uncertainty Propagation

Boundary localization errors can affect every downstream measurement.

ReliefForge investigates the propagation of uncertainty through:

- Boundary perturbation
- Measurement noise injection
- Monte Carlo simulation
- Bootstrap resampling
- Block bootstrap
- Linearized uncertainty estimation
- Coefficient sensitivity analysis
- Specimen-level calibration

These experiments quantify the internal stability of the measurement pipeline under controlled perturbations.

---

## Experimental Results

### Titanium Groove Segmentation

The following results summarize the consolidated evaluation of laser-processed Ti6Al4V surface sections.

The evaluation includes 34 measured maps from 17 specimens, with historical assessments from two independent readers.

#### Consolidated interval benchmark

| Method | Interval IoU ↑ | Edge MAE ↓ (µm) | Width AE ↓ (µm) | Recall ↑ | Within 5 µm ↑ |
|---|---:|---:|---:|---:|---:|
| **ReliefForge Consensus** | **0.8300** | 3.426 | 6.133 | **100.0%** | **83.3%** |
| RF Fallback | 0.7604 | 7.710 | 14.631 | **100.0%** | 66.7% |
| ReliefForge 6.0 | 0.7531 | 7.401 | 14.425 | **100.0%** | 58.3% |
| RF1 Local | 0.7063 | 5.054 | 8.669 | 95.2% | 70.8% |
| Local Otsu | 0.6971 | 5.465 | 9.560 | 95.2% | 70.8% |
| Otsu | 0.6883 | 8.806 | 17.269 | 95.2% | 50.0% |
| Strict | 0.6734 | 7.999 | 15.736 | 95.2% | 50.0% |
| RFSeg2 DP | 0.6566 | 2.855 | 5.071 | 71.4% | 64.6% |
| Local Refine | 0.6561 | 2.855 | 5.162 | 71.4% | 64.6% |
| ReliefForge 1.0 | 0.6549 | **2.718** | **4.614** | 71.4% | 66.7% |
| Without longitudinal refinement | 0.5946 | 4.866 | 9.000 | 71.4% | 50.0% |
| U-Net | 0.5883 | 9.930 | 19.202 | 85.7% | 50.0% |
| Geometry-aware network | 0.5764 | 11.451 | 22.327 | 85.7% | 50.0% |
| Adaptive thresholding | 0.5552 | 7.401 | 14.186 | 90.5% | 41.7% |
| Watershed | 0.4968 | 6.259 | 11.010 | 76.2% | 35.4% |
| Frangi | 0.4716 | 9.083 | 17.942 | 90.5% | 18.8% |
| Without grid estimation | 0.3984 | 9.680 | 18.948 | 85.7% | 18.8% |

Edge and width errors are conditional on successful detection. Interval IoU incorporates missed positive sections. The within-5-µm metric requires successful detection and a mean boundary error of at most 5 µm.

### Consensus vs. Otsu

| Metric | Otsu | Consensus | Observed change |
|---|---:|---:|---:|
| Interval IoU | 0.6883 | **0.8300** | +14.17 pp |
| Recall | 95.2% | **100.0%** | +4.8 pp |
| Within 5 µm | 50.0% | **83.3%** | +33.3 pp |
| Conditional edge MAE | 8.806 µm | **3.426 µm** | −61.1% |
| Conditional width error | 17.269 µm | **6.133 µm** | −64.5% |
| False-positive rate | 100.0% | **75.0%** | −25.0 pp |

The relative error reductions above describe the aggregate results. Paired comparisons use the common eligible observations for each metric.

> [!IMPORTANT]
> The titanium benchmark evaluates one-dimensional groove intervals extracted from measured surfaces. Independent dense pixel-level annotations are unavailable for these maps. The reported interval IoU therefore describes section localization.

### Statistical Evaluation

The consolidated evaluation incorporates specimen-level aggregation and paired statistical comparisons.

| Property | Value |
|---|---:|
| Reader status agreement | 91.18% |
| Cohen's κ | 0.8452 |
| Positive sections per reader | 21 |
| Positive specimen groups | 12 |
| Negative sections per reader | 4 |
| Excluded sections per reader | 9 |
| Bootstrap resamples | 50,000 |

Selected exploratory comparisons for interval IoU are presented below.

| Consensus compared with | Δ IoU | 95% bootstrap interval | Raw p | Holm-adjusted p |
|---|---:|---:|---:|---:|
| Adaptive thresholding | +0.27477 | [0.20298, 0.34390] | 0.00049 | **0.03125** |
| Without grid estimation | +0.43158 | [0.34151, 0.52073] | 0.00049 | **0.03125** |
| Watershed | +0.33313 | [0.17571, 0.51422] | 0.00098 | 0.06055 |
| Frangi | +0.35841 | [0.22209, 0.49959] | 0.00098 | 0.06055 |
| Otsu | +0.14168 | [0.05910, 0.23096] | 0.01025 | 0.43945 |
| ReliefForge 1.0 | +0.17506 | [0.03184, 0.33563] | 0.00977 | 0.43945 |
| RF Fallback | +0.06959 | [0.02134, 0.12836] | 0.00977 | 0.43945 |

The statistical analysis uses paired specimen-level differences, two-sided exact sign-flip tests, and Holm correction across the consolidated comparison family.

The Consensus configuration achieved the highest observed interval IoU. Its advantage over Otsu did not reach statistical significance after multiple-comparison correction.

The limited number of negative sections also restricts conclusions about specificity.

---

## Deep Learning Benchmarks

The E06 experimental block evaluates ten neural architectures across two distinct segmentation tasks.

| Setting | Configuration |
|---|---|
| Architectures | 10 |
| Tasks | 2 |
| Random seeds | 3 |
| Training budget | 1,200 updates per run |
| Total completed runs | 60 / 60 |
| Execution | CPU and CUDA |
| GPU | NVIDIA A100 40 GB |

### Architectures

- U-Net
- Attention-based U-Net
- U-Net++
- Feature Pyramid Network
- DeepLabV3+
- ConvNeXt-based segmentation
- SegFormer-B0
- SegFormer-B2
- DINOv2-based segmentation
- DINOv3-based segmentation

The benchmark includes compact trainable networks and pretrained feature-extraction configurations. Training strategies and parameter counts vary across architectures.

### Synthetic Groove Segmentation

| Architecture | IoU ↑ | Dice ↑ | Precision ↑ | Recall ↑ |
|---|---:|---:|---:|---:|
| **Attention** | **0.7402** | **0.8043** | 0.8300 | **0.8405** |
| U-Net | 0.7303 | 0.7956 | 0.8231 | 0.8359 |
| DINOv2 | 0.6240 | 0.7441 | 0.7022 | 0.8337 |
| ConvNeXt | 0.6006 | 0.6618 | 0.8926 | 0.6756 |
| SegFormer-B2 | 0.5755 | 0.6429 | 0.8891 | 0.6442 |
| DeepLabV3+ | 0.5597 | 0.6249 | 0.8543 | 0.6517 |
| SegFormer-B0 | 0.5514 | 0.6149 | **0.9452** | 0.5867 |
| DINOv3 | 0.3796 | 0.5061 | 0.4880 | 0.6079 |
| FPN | 0.3093 | 0.3435 | 0.9098 | 0.3438 |
| U-Net++ | 0.3089 | 0.3309 | 0.9221 | 0.3351 |

### VISION Industrial Defect Segmentation

| Architecture | IoU ↑ | Dice ↑ | Precision ↑ | Recall ↑ |
|---|---:|---:|---:|---:|
| **DINOv2** | **0.1141** | **0.1797** | **0.1625** | 0.5028 |
| DINOv3 | 0.0551 | 0.0946 | 0.0779 | 0.4691 |
| FPN | 0.0492 | 0.0807 | 0.0828 | 0.3137 |
| DeepLabV3+ | 0.0489 | 0.0837 | 0.0784 | 0.3864 |
| ConvNeXt | 0.0432 | 0.0705 | 0.0779 | 0.3011 |
| U-Net | 0.0294 | 0.0531 | 0.0379 | 0.5815 |
| Attention | 0.0231 | 0.0430 | 0.0261 | **0.6225** |
| U-Net++ | 0.0223 | 0.0402 | 0.0392 | 0.3287 |
| SegFormer-B0 | 0.0175 | 0.0314 | 0.0404 | 0.3219 |
| SegFormer-B2 | 0.0059 | 0.0111 | 0.0178 | 0.0622 |

These tables reproduce the original E06 aggregate summaries.

The harmonized analysis additionally computes class-balanced metrics on positive reference masks.

| Task | Leading architecture | Positive-mask IoU | Positive-mask Dice |
|---|---|---:|---:|
| Synthetic | Attention | 0.7766 ± 0.0134 | 0.8439 ± 0.0088 |
| VISION | DINOv2 | 0.1754 ± 0.0054 | 0.2761 ± 0.0080 |

Values are reported as mean ± standard deviation across three training seeds.

### Observations

The relative ranking of neural architectures changes substantially across the two tasks.

Compact convolutional architectures achieve strong results on simulated groove geometry. Pretrained DINOv2 features achieve the highest observed overlap on the VISION validation data under the evaluated training budget.

The VISION task remains challenging due to sparse foreground regions, class imbalance, and limited annotated training data.

Synthetic groove masks, real titanium intervals, and industrial defect masks represent separate prediction targets.

---

## From Segmentation to Metrology

One of the main research directions in ReliefForge concerns the propagation of segmentation errors into geometric measurements.

### Boundary Perturbation Study

Controlled perturbations are introduced into estimated profile boundaries.

| Boundary shift (samples) | NRMSE ↓ | Geometry error ↓ | Usable profiles ↑ |
|---:|---:|---:|---:|
| 1 | 0.1466 | 0.0962 | 100.00% |
| 2 | 0.1906 | 0.1481 | 100.00% |
| 3 | 0.2342 | 0.2070 | 100.00% |
| 5 | 0.3283 | 0.3604 | 96.63% |
| 10 | 0.4745 | 0.6310 | 86.70% |

The experiment demonstrates how localization uncertainty affects reconstruction accuracy and geometric consistency.

Increasing the boundary perturbation from one to ten samples produced approximately:

- **3.24×** higher normalized reconstruction error
- **6.56×** higher geometric error
- **13.3 percentage points** lower profile usability

These results motivate the joint evaluation of segmentation and downstream measurement quality.

### Profile Approximation Benchmark

Historical ReliefForge 4.5 experiments evaluate profile transfer between two portions of the same measured surface.

The primary comparison includes 142 eligible profile pairs.

| Method | Shape MAE ↓ (µm) | Geometry error ↓ | Coefficient disagreement ↓ (µm) |
|---|---:|---:|---:|
| Fixed spline | **1.0283** | 0.2582 | 2.4504 |
| Fixed Bernstein | 1.0285 | 0.2584 | 2.3845 |
| Equal-weight objective | 1.0288 | 0.2581 | 2.4195 |
| Joint geometry | 1.0294 | **0.2577** | 2.3966 |
| Shape only | 1.0315 | 0.2582 | 3.3599 |
| Multi-objective selection | 1.0318 | 0.2581 | 2.4367 |
| Stability only | 1.0329 | 0.2586 | **2.3258** |
| Polynomial degree 4 | 1.0417 | 0.2604 | 3.4395 |
| Super-Gaussian | 1.0621 | 0.2634 | 3.8911 |
| Quadratic | 1.0660 | 0.2629 | 3.0309 |

The historical comparison illustrates the trade-off between shape accuracy, geometric preservation, and coefficient stability.

The joint superiority criterion was not met in this experiment.

The two portions share a measured map, and their comparison provides evidence of internal consistency.

---

## Experimental Protocol

ReliefForge 6.0 organizes the research into 40 experimental entries.

| Block | Research direction |
|---|---|
| E01–E04 | Dataset validation, surface analysis, reference estimation |
| E05–E08 | Segmentation baselines, neural models, hybrid methods |
| E09–E12 | Transfer across specimens, materials, processes, and domains |
| E13–E16 | RGB, height-map, and multimodal diagnostics |
| E17–E20 | Synthetic evaluation and artificial feature injection |
| E21–E24 | Mathematical representations and adaptive basis selection |
| E25–E28 | Multi-objective optimization and solution selection |
| E29–E32 | Boundary sensitivity and uncertainty propagation |
| E33–E36 | Ablations and downstream measurement analysis |
| E37–E40 | Runtime, memory, scalability, and failure analysis |

Individual experimental entries depend on available inputs, compatible dependencies, and historical artifacts.

The recorded coverage and issue reports should be consulted when determining the completeness of a particular run.

---

## Datasets

### Ti6Al4V Surface Topography

**Source:** Moreira et al. (2024)

[![Dataset DOI](https://img.shields.io/badge/DOI-10.17632%2F8df2swps9b.1-blue)](https://doi.org/10.17632/8df2swps9b.1)

The dataset provides measured titanium surface topography, mean profiles, and roughness parameters.

ReliefForge uses these measurements for:

- Groove localization
- Geometric reconstruction
- Reference surface estimation
- Coefficient stability analysis
- Boundary sensitivity experiments

| Component | Count |
|---|---:|
| Surface maps | 46 |
| Mean profiles | 46 |
| Laser-processed maps | 34 |
| EDM maps | 12 |

**Dataset license:** CC BY 4.0

### Micro-Topo

**Source:** Siemens (2023)

[![Dataset DOI](https://img.shields.io/badge/DOI-10.25835%2Fpngok8op-blue)](https://doi.org/10.25835/pngok8op)

The Micro-Topo subset provides RGB observations and corresponding surface-height measurements across different materials and manufacturing processes.

The expanded ReliefForge experiments include 304 observations.

Materials include:

- Aluminum
- Aluminum oxide
- Nickel-plated steel
- PVC
- Steel

The dataset supports surface analysis, background modeling, transfer experiments, and multimodal diagnostics.

Image correspondence and spatial registration require separate verification.

**Dataset license:** CC BY-NC 3.0

### VISION — Groove

**Source:** Bai et al. (2023)

[![arXiv](https://img.shields.io/badge/arXiv-2306.07890-B31B1B)](https://arxiv.org/abs/2306.07890)

The Groove subset provides industrial images with COCO-format defect annotations.

| Split | Images | Annotated instances |
|---|---:|---:|
| Training | 50 | 60 |
| Validation | 49 | 60 |
| Inference | 563 | Unavailable |

Defect classes include:

- `s_burr`
- `s_scratch`

The labeled splits support supervised defect segmentation. The inference split is excluded from quantitative evaluation requiring reference annotations.

Access is subject to the original dataset provider's terms.

### Synthetic and Injected Surfaces

ReliefForge generates controlled surface features to evaluate segmentation and reconstruction under known geometric conditions.

| Experimental population | Count |
|---|---:|
| Fully synthetic surfaces | 10,000 |
| Injected features on measured backgrounds | 3,000 |
| Total | 13,000 |

For injected experiments, the evaluation target describes the artificially added feature.

Existing structures in the measured background may remain unannotated.

---

## Getting Started

### 1. Clone the repository

Using SSH:

```bash
git clone git@github.com:cataug/ReliefForge.git
cd ReliefForge
```

Using HTTPS:

```bash
git clone https://github.com/cataug/ReliefForge.git
cd ReliefForge
```

### 2. Create a Python environment

Python 3.12 is recommended.

```bash
python3 -m venv .venv_rfbench

source .venv_rfbench/bin/activate

python -m pip install --upgrade pip setuptools wheel
```

### 3. Install scientific dependencies

```bash
python -m pip install \
    numpy==1.26.4 \
    scipy==1.14.1 \
    pandas \
    matplotlib \
    Pillow \
    scikit-learn \
    scikit-image \
    PyWavelets \
    pymoo \
    pycocotools \
    tqdm \
    psutil
```

### 4. Install deep learning dependencies

For an environment compatible with the original CUDA 12.4 configuration:

```bash
python -m pip install \
    torch==2.6.0 \
    torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu124
```

```bash
python -m pip install \
    transformers \
    timm \
    segmentation-models-pytorch \
    huggingface-hub \
    safetensors
```

Select a compatible PyTorch distribution for the target hardware.

Some experiments require pretrained weights and access to external model repositories.

### 5. Verify the environment

```bash
python - <<'PY'
import sys
import numpy
import scipy
import torch

print("Python:", sys.version)
print("NumPy:", numpy.__version__)
print("SciPy:", scipy.__version__)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "VRAM:",
        round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        "GiB"
    )
PY
```

---

## Data Preparation

The repository is distributed as a research code and results archive.

Large raw datasets, training checkpoints, and heavyweight intermediate artifacts are excluded from the GitHub distribution.

### Download the lightweight dataset subset

```bash
python -u reliefforge_lite.py \
    --root "$PWD" \
    --pairs 32
```

For the gated VISION dataset:

```bash
python -u reliefforge_lite.py \
    --root "$PWD" \
    --only vision \
    --ask-token
```

A Hugging Face account with the required dataset permissions may be necessary.

### Inspect the dataset manifest

```bash
python -u reliefforge_manifest.py \
    --root "$PWD"
```

The manifest provides information about:

- Available datasets
- File counts and storage requirements
- Image and height-map dimensions
- Surface and profile correspondence
- COCO annotations
- Missing observations

The lightweight download provides an initial subset. The expanded experimental configuration requires additional Micro-Topo observations and historical processing artifacts.

See [`reliefforge_extend_micro.py`](reliefforge_extend_micro.py) for the extended dataset preparation workflow.

---

## Running ReliefForge 6.0

The latest research series is located in [`ReliefForge_6_0`](ReliefForge_6_0/).

Run the following commands from the repository root after preparing the required inputs.

### Smoke test

```bash
bash ReliefForge_6_0/run.sh smoke \
    --jobs 4
```

### CPU experiments

```bash
bash ReliefForge_6_0/run.sh full \
    --jobs 6
```

### CPU and GPU experiments

```bash
bash ReliefForge_6_0/run.sh full \
    --jobs 6 \
    --gpu
```

### Neural benchmark

```bash
bash ReliefForge_6_0/run.sh neural
```

### Inspect execution status

```bash
bash ReliefForge_6_0/run.sh status
```

### Regenerate the experimental report

```bash
bash ReliefForge_6_0/run.sh report
```

### Run a separate experimental configuration

```bash
bash ReliefForge_6_0/run.sh full \
    --jobs 6 \
    --tag independent_run
```

> [!NOTE]
> Some experimental blocks consume outputs from earlier ReliefForge versions. A fresh clone may lack the raw measurements, archived predictions, intermediate masks, and pretrained weights required for complete reproduction.
>
> Use a separate run tag when changing inputs or experimental configurations.

---

## Inspecting Existing Results

The repository includes historical experiment summaries, statistical tables, logs, and visualization scripts.

The following command locates consolidated reports without starting new training.

```bash
find STATS ReliefForge_6_0 \
    -type f \
    \( -name "SUMMARY.txt" \
       -o -name "neural_summary.csv" \
       -o -name "Ti_1D.csv" \
       -o -name "Ti_consensus_paired.csv" \) \
    -print
```

### Print available consolidated metrics

```bash
python - <<'PY'
from pathlib import Path
import pandas as pd

root = Path("STATS/FINAL")

targets = [
    "Ti_1D.csv",
    "Ti_consensus_paired.csv",
    "E06_FINAL.csv",
    "E06_BY_CLASS.csv",
    "RF5_FINAL.csv",
]

for name in targets:
    files = sorted(root.rglob(name))

    if not files:
        continue

    path = files[-1]
    data = pd.read_csv(path)

    print("\n" + "=" * 80)
    print(path)
    print("Rows:", len(data))
    print("=" * 80)
    print(data.head(25).round(5).to_string(index=False))
PY
```

### Statistical audit of historical segmentation results

```bash
python -u rfseg_audit.py \
    --root "$PWD"
```

This audit requires the corresponding historical segmentation tables.

---

## Visualizations

ReliefForge provides a dedicated visualization workflow for quantitative and qualitative analysis.

<div align="center">

### [Explore the Figure Gallery](FIGURES/)

### [Explore Consolidated Statistics](STATS/)

</div>

### Quantitative figures

The statistical visualization suite covers:

- Segmentation benchmark comparisons
- Paired confidence intervals
- Boundary localization errors
- Architecture rankings
- Synthetic and injected surface experiments
- Neural segmentation performance
- Reference surface estimation
- Optimization performance
- Adaptive basis selection
- Ablation studies
- Uncertainty propagation
- Coefficient stability
- Calibration
- Runtime and scalability
- Cross-domain evaluation

### Qualitative figures

The qualitative gallery supports visual inspection of:

- Measured surface topography
- Candidate groove masks
- Refined segmentation boundaries
- Cross-sectional profiles
- Longitudinal groove behavior
- Three-dimensional surface representations
- Failure cases and ambiguous regions

### Pareto analysis

The optimization gallery investigates:

- Empirical Pareto fronts
- Shape–complexity trade-offs
- Geometry preservation
- Multi-objective solution distributions
- Sensitivity to representation choice
- Paired optimization comparisons

### Generate statistical figures

```bash
python -u rf_figures.py \
    --root "$PWD" \
    --dpi 300 \
    --svg
```

### Generate qualitative and Pareto figures

```bash
python -u rf_gallery.py \
    --root "$PWD" \
    --run full \
    --dpi 300 \
    --svg
```

Figure generation requires the corresponding consolidated statistics and, for surface visualizations, the original measurement and segmentation artifacts.

The visualization scripts support high-resolution raster graphics and scalable vector output.

---

## Repository Structure

| Directory | Description |
|---|---|
| [`ReliefForge_6_0/`](ReliefForge_6_0/) | Integrated experimental framework |
| [`ReliefForge_5_0/`](ReliefForge_5_0/) | Advanced profile reconstruction and optimization |
| [`ReliefForge_4_6/`](ReliefForge_4_6/) | Metrology experiments and extended evaluation |
| [`ReliefForge_4_5/`](ReliefForge_4_5/) | Joint estimation, uncertainty, and multi-objective experiments |
| [`ReliefForge_Seg/`](ReliefForge_Seg/) | Initial segmentation framework |
| [`RFSeg2/`](RFSeg2/) | Refined segmentation and boundary optimization |
| [`AUTO_V48/`](AUTO_V48/) | Automated experimental configurations |
| [`TEST_V47/`](TEST_V47/) | Metrology evaluation experiments |
| [`PARETO_V3/`](PARETO_V3/) | Earlier multi-objective learning experiments |
| [`PILOT/`](PILOT/) | Pilot experiments and feasibility diagnostics |
| [`experiments_adaptive_v2/`](experiments_adaptive_v2/) | Early adaptive benchmark results |
| [`QUALITATIVE/`](QUALITATIVE/) | Historical qualitative evaluations |
| [`RESCUE/`](RESCUE/) | Recovery experiments and execution utilities |
| [`FIGURES/`](FIGURES/) | Research figures and visualization galleries |
| [`STATS/`](STATS/) | Statistical reports and consolidated results |

### Main utilities

| Script | Purpose |
|---|---|
| [`reliefforge_lite.py`](reliefforge_lite.py) | Lightweight dataset acquisition |
| [`reliefforge_extend_micro.py`](reliefforge_extend_micro.py) | Micro-Topo dataset expansion |
| [`reliefforge_manifest.py`](reliefforge_manifest.py) | Dataset inventory and validation |
| [`reliefforge_diagnose.py`](reliefforge_diagnose.py) | Prediction diagnostics |
| [`reliefforge_peek.py`](reliefforge_peek.py) | Historical experiment inspection |
| [`reliefforge_pilot.py`](reliefforge_pilot.py) | Pilot experiments |
| [`reliefforge_pilot_audit.py`](reliefforge_pilot_audit.py) | Pilot validation audit |
| [`reliefforge_pareto_v3.py`](reliefforge_pareto_v3.py) | Multi-objective learning experiments |
| [`reliefforge_metrology_v47.py`](reliefforge_metrology_v47.py) | Metrology experiments |
| [`reliefforge_auto_v48.py`](reliefforge_auto_v48.py) | Automated evaluation |
| [`rfseg_audit.py`](rfseg_audit.py) | Statistical segmentation audit |
| [`rfseg_bridge.py`](rfseg_bridge.py) | Cross-version segmentation integration |
| [`rf_final.py`](rf_final.py) | Historical result aggregation |
| [`rf_final_fast.py`](rf_final_fast.py) | Accelerated result aggregation |
| [`rf_figures.py`](rf_figures.py) | Statistical figure generation |
| [`rf_gallery.py`](rf_gallery.py) | Qualitative and Pareto visualization |

---

## Evaluation Metrics

### Segmentation

The framework evaluates spatial overlap using Intersection over Union

$$
\operatorname{IoU}(P,G)=
\frac{|P\cap G|}{|P\cup G|}
$$

and the Dice coefficient

$$
\operatorname{Dice}(P,G)=
\frac{2|P\cap G|}{|P|+|G|}.
$$

Additional segmentation metrics include:

- Precision
- Recall
- False-positive rate
- Matthews correlation coefficient
- Positive-mask IoU
- Positive-mask Dice
- Empty-image false-positive frequency

### Boundary localization

For predicted boundaries $(\widehat{x}_L,\widehat{x}_R)$ and reference boundaries $(x_L,x_R)$, the mean boundary error is

$$
E_{\mathrm{edge}}=
\frac{
|\widehat{x}_L-x_L|+
|\widehat{x}_R-x_R|
}{2}.
$$

The absolute width error is

$$
E_{\mathrm{width}}=
\left|
(\widehat{x}_R-\widehat{x}_L)
-
(x_R-x_L)
\right|.
$$

### Profile reconstruction

The approximation benchmark includes:

- Mean absolute error
- Root mean square error
- Normalized reconstruction error
- Relative depth error
- Relative cross-sectional area error
- Coefficient disagreement
- Perturbation sensitivity
- Representation complexity

### Statistical inference

The evaluation utilities support:

- Specimen-balanced aggregation
- Group-aware cross-validation
- Paired comparisons
- Cluster bootstrap confidence intervals
- Exact sign-flip tests
- Holm multiple-comparison correction
- Inter-reader agreement
- Seed-level variability analysis

---

## Reproducibility

### Reference execution environment

| Component | Configuration |
|---|---|
| Operating system | Linux |
| Python | 3.12.3 |
| NumPy | 1.26.4 |
| SciPy | 1.14.1 |
| PyTorch | 2.6.0+cu124 |
| GPU | NVIDIA A100 PCIe 40 GB |
| System memory | Approximately 62 GiB |
| Execution | CPU and CUDA |

The repository includes scripts and results from multiple experimental generations. Individual modules may have different optional dependencies and execution requirements.

### Reproducibility principles

- Preserve specimen-level grouping.
- Keep calibration and evaluation roles explicit.
- Record random seeds and training budgets.
- Preserve missing and invalid observations.
- Compare methods on common eligible observations.
- Report conditional errors together with detection coverage.
- Distinguish exploratory analysis from independent validation.
- Preserve unsuccessful experiments and failure reports.
- Separate simulation-based evaluation from measured-surface evaluation.

Numerical differences may occur across hardware platforms, linear algebra libraries, and dependency versions.

---

## Research Evolution

ReliefForge evolved through several experimental stages.

```mermaid
flowchart LR
    A["V2<br/>Profile prediction"] --> B["V3<br/>Multi-objective learning"]
    B --> C["V4<br/>Localized metrology"]
    C --> D["V5<br/>Adaptive reconstruction"]
    C --> E["Segmentation<br/>RFSeg and RFSeg2"]
    D --> F["V6<br/>Integrated evaluation"]
    E --> F
    F --> G["Statistical audit<br/>and visualization"]

    style A fill:#64748B,color:#fff
    style B fill:#64748B,color:#fff
    style C fill:#315B7D,color:#fff
    style D fill:#00796B,color:#fff
    style E fill:#00796B,color:#fff
    style F fill:#17365D,color:#fff
    style G fill:#6A4C93,color:#fff
```

| Generation | Main research question |
|---|---|
| V2 | Can surface profiles be predicted from available observations? |
| V3 | Can multi-objective learning improve reconstruction and segmentation? |
| V4 | How should localized material-removal profiles be measured? |
| V5 | How can competing geometric and approximation objectives be balanced? |
| RFSeg | How accurately can candidate groove boundaries be detected? |
| RFSeg2 | Can complementary segmentation strategies improve localization? |
| V6 | How do segmentation, approximation, and uncertainty interact? |

Early experiments revealed substantial limitations in predicting arbitrary surface profiles from indirect observations.

Subsequent research focused on localized surface features, explicit geometric measurements, and the propagation of segmentation errors into profile reconstruction.

Historical implementations remain available to support methodological comparison and trace the development of the framework.

---

## Limitations

ReliefForge is experimental research software.

The current evaluation has several important limitations.

- Independent dense groove annotations are unavailable for measured titanium maps.
- The real titanium section benchmark contains a limited number of independent specimens.
- Specificity estimates are based on a small negative population.
- Historical section annotations have informed method development.
- Synthetic data may differ substantially from measured industrial surfaces.
- Artificial injection experiments evaluate the known injected signal.
- Some profile reconstruction targets are derived algorithmically.
- Multimodal correspondence requires independent registration verification.
- Neural architectures are evaluated under a fixed training budget.
- Observed improvements require independent external validation before broader performance claims can be established.

The reported experiments support comparative analysis within the documented protocols.

Industrial deployment requires application-specific validation, physical calibration, and acceptance criteria.

---

## Data Availability

The original datasets remain available through their respective providers.

| Dataset | Source |
|---|---|
| Ti6Al4V | [Mendeley Data](https://doi.org/10.17632/8df2swps9b.1) |
| Micro-Topo | [Research Data Repository](https://doi.org/10.25835/pngok8op) |
| VISION | [Original publication](https://arxiv.org/abs/2306.07890) |

Users are responsible for complying with the original dataset licenses, access conditions, and redistribution restrictions.

Pretrained neural network weights remain subject to their respective licenses.

---

## Citation

If you use ReliefForge in academic research, please cite this software repository and the original datasets associated with your experiments.

```bibtex
@misc{malashin2026reliefforge,
  author       = {Malashin, Ivan},
  title        = {{ReliefForge}: Geometry-Aware Surface Segmentation
                  and Multi-Objective Profile Reconstruction
                  for Industrial Metrology},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/cataug/ReliefForge}
}
```

The software citation identifies the research repository. A formal publication reference can be added when available.

---

## Acknowledgements

This research builds upon publicly available industrial surface measurements, computer vision datasets, and open scientific software.

The author acknowledges the contributions of the original dataset providers and the developers of NumPy, SciPy, scikit-image, scikit-learn, PyTorch, Matplotlib, and the associated scientific computing ecosystem.

---

<div align="center">

**ReliefForge**

Industrial Surface Metrology · Computer Vision · Multi-Objective Optimization

[Repository](https://github.com/cataug/ReliefForge) ·
[Figures](FIGURES/) ·
[Statistics](STATS/) ·
[Research Framework](ReliefForge_6_0/)

</div>
