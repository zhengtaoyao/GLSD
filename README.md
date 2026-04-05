# GLSD: Geodesic Latent Speculative Decoding

**Geodesic Latent Speculative Decoding: Accelerating LLM Inference via Geometry-Aware Drafting on the Hypersphere**

> **Abstract:** We introduce GLSD, a framework that performs speculative drafting in a continuous latent space on the unit hypersphere $\mathbb{S}^{d-1}$. A lightweight Transformer codec maps token blocks to $L_2$-normalized latent vectors; a Diffusion Transformer (DiT) drafter predicts future blocks via *geodesic flow matching* — SLERP interpolation, tangent-space velocity regression, and exponential-map ODE integration — respecting the manifold geometry throughout. GLSD-Geodesic achieves **3.63–4.38× lossless speedup** over autoregressive decoding across 5 benchmarks and 2 backbone LLMs.

---

## Architecture Overview

```
┌────────────────────────────────────────────────────────────┐
│                    GLSD Pipeline                           │
│                                                            │
│  Prompt ──► Codec Encoder ──► Latent z ∈ S^{d-1}          │
│                                    │                       │
│                    ┌───────────────▼──────────────┐        │
│                    │  Geodesic Flow-Matching      │        │
│                    │  DiT Drafter (~200M params)  │        │
│                    │                              │        │
│                    │  x₀ ~ Uniform(S^{d-1})      │        │
│                    │      │                       │        │
│                    │  ODE: exp_map integration    │        │
│                    │      │                       │        │
│                    │  ẑ₁...ẑ_K ∈ S^{d-1}         │        │
│                    └───────────────┬──────────────┘        │
│                                    │                       │
│  ẑ ──► Codec Decoder ──► Speculated Tokens                │
│                                    │                       │
│  Tokens ──► Frozen Verifier LLM (single forward pass)     │
│                                    │                       │
│  Accept / Rollback ──► Output Tokens                      │
└────────────────────────────────────────────────────────────┘
```

### Core Components

| Component | Architecture | Parameters | Description |
|-----------|-------------|------------|-------------|
| **Codec Encoder** | 6-layer Transformer | ~25M | Token block → latent vector on $\mathbb{S}^{d-1}$ via concat pooling + L2-norm |
| **Codec Decoder** | 6-layer Transformer | ~25M | Latent vector → token logits via cross-attention (weight-tied with encoder) |
| **DiT Drafter** | 12-layer DiT with adaLN | ~200M | Velocity field $v_\theta(x_t, t, c)$ for geodesic flow matching |
| **Verifier** | Frozen target LLM | 7–8B (4-bit) | Single-pass verification of speculated token blocks |

### Key Technical Details

- **Latent space:** $d_\text{latent} = 256$, vectors on $\mathbb{S}^{255}$
- **Block size:** $B = 4$ tokens per block (configurable)
- **Speculative blocks:** $K = 4$ blocks per draft call
- **ODE integration:** Midpoint method, 20 steps, with exponential map on $\mathbb{S}^{d-1}$
- **Flow matching:** Geodesic (SLERP) interpolation with tangent-space velocity regression
- **Curvature regularizer:** Jacobi-field derived loss for near-antipodal stability ($\lambda_\text{curv} = 0.01$)
- **Acceptance:** Greedy (exact match / lossless), token-level, or block-level strategies

---

## Project Structure

```
glsd-release/
├── configs/
│   ├── default.yaml              # Default configuration
│   ├── train/
│   │   ├── codec.yaml            # Codec training config
│   │   └── drafter.yaml          # Drafter training config
│   ├── eval/
│   │   ├── gsm8k.yaml            # GSM8K evaluation config
│   │   ├── math500.yaml          # MATH-500 evaluation config
│   │   └── countdown.yaml        # Countdown evaluation config
│   └── drafter/
│       └── geodesic.yaml         # Geodesic drafter config
├── src/
│   ├── codec/
│   │   ├── latent_vae.py         # Latent Reasoning Codec (encoder + decoder)
│   │   ├── block_tokenizer.py    # Block-level tokenization utilities
│   │   └── losses.py             # Codec losses (reconstruction, vMF KL, smoothness)
│   ├── drafter/
│   │   ├── dit.py                # Diffusion Transformer (DiT) architecture
│   │   ├── flow_matching.py      # Flow matching training + inference
│   │   ├── geodesic.py           # Geodesic flow targets, ODE solver, curvature loss
│   │   └── scheduler.py          # Noise/timestep schedules
│   ├── speculative/
│   │   ├── engine.py             # Main speculative decoding engine
│   │   ├── verifier.py           # Frozen LLM verifier wrapper
│   │   ├── acceptance.py         # Acceptance strategies (greedy/token/block)
│   │   └── rollback.py           # Rollback manager and statistics
│   ├── models/
│   │   └── backbone.py           # Verifier backbone loader (Qwen, Llama, etc.)
│   ├── data/
│   │   ├── reasoning_dataset.py  # Training data loaders
│   │   ├── gsm8k.py              # GSM8K benchmark loader
│   │   ├── math500.py            # MATH-500 benchmark loader
│   │   └── countdown.py          # Countdown benchmark loader
│   ├── eval/
│   │   ├── evaluator.py          # Evaluation harness
│   │   └── metrics.py            # Answer extraction and scoring
│   └── utils/
│       ├── manifold.py           # Hyperspherical geometry (slerp, exp_map, log_map, etc.)
│       ├── distributed.py        # Checkpoint loading utilities
│       └── logging.py            # Logging and metric tracking
├── scripts/
│   ├── generate_training_data.py # Generate model responses for codec training
│   ├── train_codec.py            # Train the latent reasoning codec
│   ├── train_drafter.py          # Train the geodesic flow-matching drafter
│   ├── evaluate.py               # Run evaluation on benchmarks
│   ├── run_speculative_decoding.py  # Run inference on custom prompts
│   └── analyze_latent_space.py   # Latent space analysis and visualization
├── paper/
│   ├── main.tex                  # NeurIPS 2025 paper (LaTeX source)
│   ├── neurips_2025.sty          # NeurIPS style file
│   ├── tables_all.tex            # Standalone tables
│   └── figures/                  # Paper figures (PDF)
├── pyproject.toml                # Package configuration
├── requirements.txt              # Python dependencies
├── environment.yml               # Conda environment specification
├── LICENSE                       # MIT License
└── README.md                     # This file
```

---

## Installation

### Option 1: Conda (recommended)

```bash
conda env create -f environment.yml
conda activate glsd
pip install -e .
```

### Option 2: pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Requirements

- Python ≥ 3.11
- PyTorch ≥ 2.4.0 with CUDA 12.4+
- GPU: ≥ 24 GB VRAM (for 4-bit quantized 7B models)
- HuggingFace access token for gated models (Llama)

---

## Quick Start

### 1. Generate Training Data

Generate model-produced reasoning traces from the target LLM:

```bash
python scripts/generate_training_data.py \
    --backbone qwen2.5-7b \
    --max_samples 2000 \
    --max_new_tokens 256 \
    --output_path data/model_generated_gsm8k.pt
```

### 2. Train the Codec

Train the latent reasoning codec to encode/decode token blocks:

```bash
python scripts/train_codec.py \
    --backbone qwen2.5-7b \
    --data_path data/model_generated_gsm8k.pt \
    --block_size 4 \
    --latent_dim 256 \
    --d_model 512 \
    --n_heads 8 \
    --n_encoder_layers 6 \
    --n_decoder_layers 6 \
    --epochs 80 \
    --lr 1e-4 \
    --output_dir outputs/codec
```

### 3. Train the Drafter

Train the geodesic flow-matching DiT drafter:

```bash
python scripts/train_drafter.py \
    --backbone qwen2.5-7b \
    --codec_checkpoint outputs/codec/codec_best.pt \
    --data_path data/model_generated_gsm8k.pt \
    --interpolation geodesic \
    --drafter_size base \
    --epochs 200 \
    --lr 3e-4 \
    --output_dir outputs/drafter
```

### 4. Run Speculative Decoding

Run inference on a custom prompt:

```bash
python scripts/run_speculative_decoding.py \
    --backbone qwen2.5-7b \
    --codec_checkpoint outputs/codec/codec_best.pt \
    --drafter_checkpoint outputs/drafter/drafter_geodesic_best.pt \
    --interpolation geodesic \
    --prompt "What is 234 + 567? Let me think step by step." \
    --max_new_tokens 512 \
    --load_in_4bit
```

### 5. Evaluate on Benchmarks

Evaluate on GSM8K, MATH-500, or Countdown:

```bash
python scripts/evaluate.py \
    --backbone qwen2.5-7b \
    --codec_checkpoint outputs/codec/codec_best.pt \
    --drafter_checkpoint outputs/drafter/drafter_geodesic_best.pt \
    --benchmark gsm8k \
    --interpolation geodesic \
    --load_in_4bit \
    --output_dir outputs/eval
```

Compare GLSD-Geodesic vs GLSD-Euclidean vs AR baselines:

```bash
python scripts/evaluate.py \
    --backbone qwen2.5-7b \
    --codec_checkpoint outputs/codec/codec_best.pt \
    --drafter_checkpoint outputs/drafter/drafter_geodesic_best.pt \
    --drafter_euclidean_checkpoint outputs/drafter/drafter_euclidean_best.pt \
    --benchmark all \
    --compare_all \
    --load_in_4bit
```

---

## Supported Backbones

| Backbone | HuggingFace ID | Quantization | Vocab Size |
|----------|---------------|--------------|------------|
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` | 4-bit NF4 | 152,064 |
| Llama-3.1-8B-Instruct | `meta-llama/Llama-3.1-8B-Instruct` | 4-bit NF4 | 128,256 |

To use Llama models, set your HuggingFace token:
```bash
export HF_TOKEN=your_token_here
```

---

## Configuration

Default hyperparameters are in `configs/default.yaml`. Key settings:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `latent_dim` | 256 | Latent vector dimension on $\mathbb{S}^{d-1}$ |
| `block_size` | 4 | Tokens per block |
| `drafter.num_layers` | 12 | DiT transformer layers |
| `drafter.hidden_dim` | 768 | DiT hidden dimension |
| `flow_matching.num_ode_steps` | 20 | ODE integration steps |
| `flow_matching.schedule_type` | logit_normal | Timestep sampling schedule |
| `flow_matching.curvature_weight` | 0.1 | Jacobi-field regularizer weight |
| `speculative.num_speculative_blocks` | 4 | Draft blocks per round |
| `speculative.acceptance_strategy` | greedy | Acceptance: greedy / token / block |

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{glsd2025,
  title={Geodesic Latent Speculative Decoding: Accelerating LLM Inference via Geometry-Aware Drafting on the Hypersphere},
  author={Anonymous},
  booktitle={NeurIPS},
  year={2025}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
