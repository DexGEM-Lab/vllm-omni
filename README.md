# vLLM-Omni (DexGEM Lab OmniDive Fork)

This repository is the **DexGEM Lab fork of [vLLM-Omni](https://github.com/vllm-project/vllm-omni)** (based on upstream commit `b9fcf68`) adding opt-in **System 1 real-time robot policy streaming (`policy_stream_v1`)** for [OmniDive](https://github.com/DexGEM-Lab/OmniDive) ([project page](https://dex-gem.ai/omnidive/), [mirror](https://dex-gem.com/omnidive/)).

All fork behavior is **disabled by default**; legacy OpenPI WebSocket clients and non-policy serving paths remain bitwise identical to upstream.

- **Project page:** https://dex-gem.ai/omnidive/ (mirror: https://dex-gem.com/omnidive/)
- **Wire protocol & server guide:** [docs/serving/policy_stream_v1.md](docs/serving/policy_stream_v1.md)
- **OmniDive architecture & benchmarks:** [OmniDive](https://github.com/DexGEM-Lab/OmniDive) (`docs/DESIGN.md`, `docs/BENCHMARKS.md`)
- **Upstream vLLM-Omni documentation:** https://docs.vllm.ai/projects/vllm-omni/

## 1-Minute Mental Model

Blocking action-chunk inference forces a robot or simulator to either wait through a full diffusion denoise (~250–480 ms) or execute stale post-disturbance actions. With `policy_stream_v1` enabled:

1. **Latest-observation mailbox + cancel-and-replace:** The client streams fresh camera/state observations over `/v1/realtime/robot/openpi` (WebSocket subprotocol `policy_stream_v1`). When an urgent replacement arrives, the server signals shared-memory cancellation so the worker exits at the next denoising boundary (~17 ms p50 on Cosmos3-Nano, ~99 ms on π0.5).
2. **Exact worker retirement & epoch fencing:** Replacements launch only after the cancelled worker acknowledges retirement; late outputs from superseded epochs are fenced so every started request produces exactly one `done`.
3. **Real-Time Chunking (RTC) & prefix guidance:** Supports optional exact text-KV reuse (Cosmos3-Nano), action-latent continuation, and prefix guidance over issued commands.

## Quickstart

### Build / install from source

Requires Linux, CUDA 12+, an NVIDIA GPU, and a compatible vLLM installation.

```bash
git clone https://github.com/DexGEM-Lab/vllm-omni.git
cd vllm-omni
pip install -e .
```

### Enable `policy_stream_v1` in a policy stage config

Add `policy_stream: true` under `model_config.policy_server_config` in your diffusion stage YAML (see [docs/serving/policy_stream_v1.md](docs/serving/policy_stream_v1.md) for the complete MessagePack handshake and frame schema):

```yaml
model_config:
  policy_server_config:
    policy_stream: true
```

Requires Linux, CUDA 12+, an NVIDIA GPU, and a local Cosmos3-Nano or π0.5 Diffusers checkpoint:

```bash
vllm serve /path/to/cosmos3-nano-diffusers \
  --omni \
  --stage-configs-path /path/to/policy_stream_stage.yaml \
  --host 127.0.0.1 --port 8000
```

### Run fork unit tests (CPU-only, no GPU required)

```bash
python -m pytest -o addopts='' --confcutdir=tests/policy_stream \
  tests/policy_stream -q --asyncio-mode=auto
```

## Model-Weight Licenses

This fork contains inference-engine code only and distributes no model weights. External weights remain governed by their upstream licenses:

- **Cosmos3-Nano / Cosmos3-Edge:** NVIDIA Open Model License Agreement.
- **π0.5 (OpenPI / PaliGemma + Gemma):** OpenPI code is Apache-2.0; checkpoints are subject to the Gemma Terms of Use and OpenPI checkpoint terms.

## Upstream Attribution & License

This fork preserves upstream **vLLM-Omni** under the **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE). All upstream vLLM-Omni copyrights and contributor attributions remain intact.
