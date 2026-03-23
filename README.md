# Auron

Chimera hybrid GDN-Attention language models — a novel architecture combining [Gated Delta Networks](https://arxiv.org/abs/2412.06464) for O(n) recurrent processing with standard GQA attention for precise recall.

## Architecture

The **Chimera topology** splits the network into two sections:

- **Bottom (unique):** Fully independent layers for feature extraction — like the retina preprocessing before visual cortex
- **Top (shared):** Physical blocks looped N times for iterative reasoning — weight sharing that acts as learned recurrence

Both sections interleave GDN and Attention layers at a 3:1 ratio, with SwiGLU FFN on every layer. Convergence accelerators include x0 residual injection, learnable residual lambdas, and U-Net skip connections.

## Models

| Model | Unique Params | Virtual Params | Topology | Context |
|-------|--------------|----------------|----------|---------|
| [Auron-279M](https://huggingface.co/nyxia/Auron-279M) | 279M | ~350M | 4 bottom + 4×3 top (dim=1024) | 2048 |
| [Auron-510M](https://huggingface.co/nyxia/Auron-510M) | 510M | ~787M | 4 bottom + 4×3 top (dim=1536) | 2048 |
| [Auron-1.1B](https://huggingface.co/nyxia/Auron-1.1B) | 1.1B | ~1.8B | 6 bottom + 6×3 top (dim=2048) | 2048 |

## Install

```bash
# With rye
rye sync

# Or pip
pip install -e .
```

## Usage

### CLI

```bash
# Set your HF token (for private repos)
echo "HF_TOKEN=hf_your_token" > .env

# Generate
ouro "The history of"
ouro "def fibonacci(n):" --model nyxia/Auron-510M
ouro "Scientists have" --temp 1.0 --max-tokens 200
```

### Python

```python
from ouro import load_model, generate

model, tokenizer, device = load_model("nyxia/Auron-279M")
generate(model, tokenizer, device, "The history of")
```

### Sampling Parameters

Default "Double Sledgehammer" params, tuned for Auron models:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `temp` | 0.7 | Sampling temperature |
| `top_k` | 20 | Top-k filtering |
| `top_p` | 0.95 | Nucleus sampling |
| `rep_pen` | 1.15 | Repetition penalty (multiplicative, on context) |
| `presence_pen` | 2.5 | Presence penalty (additive, on generated tokens) |

## Training

These models are pretrained on a mix of:
- **75%** FineWeb-Edu — general knowledge
- **18%** StarCoderData — code (Python, JSON, Markdown)
- **5%** FineMath-4+ — mathematics
- **2%** UltraChat 200k — conversational structure (ChatML)

Tokenizer: Qwen 3 (151,936 vocab).

## License

Apache 2.0

## Credits

Built by Flo ([@nyxia](https://huggingface.co/nyxia)) & Zara. Part of the [Soulkyn](https://soulkyn.com) project.
