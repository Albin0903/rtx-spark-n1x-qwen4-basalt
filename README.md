# Qwen4-35B-A3B on RTX Spark N1X — a measured Windows ARM64 recipe

Basalt on an NVIDIA GB10 inside a **Windows 11 ARM64** laptop: the launch script,
the validation tools, and the numbers we measured on the way. No model weights,
adapters or machine logs are shipped here.

Everything below was measured on one host, by this repository's scripts. It is a
recipe for that host, not a promise for another pack, driver or build.

## Headline numbers (2026-12-10, engine build `601c0a7455`)

| What | Protocol | Result |
|---|---|---|
| Decode, cold | `basalt-bench --community`, engine defaults | **121** conversation / **294** structured (93.9 % draft accept) / **90.5** prose tok/s |
| Prefill, cold | same run | **5 475** tok/s at 16K, **6 125** tok/s at 64K |
| Serving, 16 slots | `-Profile agents`, `T=0`, warm | C=1 **134** tok/s (TTFT 0.83 s) · C=4 **259** (1.42 s) · C=8 **368** (1.95 s) · C=16 **568** tok/s (2.70 s) |
| Prefix cache | `prompt_end_ckpt=1` | **2 106 / 2 107** tokens reused (99.95 %) on a repeat prompt |
| Long context | 64K needles | **6/6** keys recovered, TTFT 9.4–9.5 s |
| Correctness | 14 OpenAI contracts · 3 greedy prompts | **14/14** · **3/3 byte-identical** |

Full tables, per-run detail and the method: [`docs/results-2026-12-10.md`](docs/results-2026-12-10.md).

## What this build changed

The launcher turns on the four settings that showed no regression. The rest stay
opt-in, because each one costs something somewhere.

| Flag | Effect measured here | Default in launcher |
|---|---|---|
| `--exp qsa_rg_v2=1` | prefill 16K: 5 292 → **5 434** tok/s (+2.7 %) | on |
| `--exp gdn_decay_clamp=1` | GDN decay clamped to `[-88, 0]`, bit-exact | on |
| `--exp prompt_end_ckpt=1` | conversation cache hit at prompt end, TTFT −1.9 % to −6.1 % with the bundle | on |
| `--pin-pcores` | ARM64 P-core affinity, bit-exact | on (`-PinPCores`) |
| `--exp df2_overlap=1` | +4.8 % at C=4 warm, **−4.2 %** at C=1 | opt-in |
| `--exp df2_conf_min=X` | draft-confidence gate, greedy only | opt-in |
| `--refusal-guard` | blocks a silent refusal on tool calls | opt-in |
| `--vision-fp8` | halves ViT weight VRAM, +12–16 % encode latency | opt-in |

## Reproduce

**1. Build** — an ARM64 Visual Studio Developer PowerShell, MSVC, CMake 3.24+,
Ninja, CUDA 13.5:

```powershell
$env:BASALT_SOURCE_DIR = 'C:/AI/tools/basalt-v075-source'
$env:CUDA_PATH = 'C:/AI/tools/basalt-sdk/cuda'
./scripts/build_basalt_win_arm64.ps1
```

**2. Launch** — `agents` is the daily profile (16 slots, 131K context, NVFP4,
DFlash2, PLE in RAM):

```powershell
$env:BASALT_SERVER_DIR = 'C:/AI/tools/basalt-qwen4-n1x'
$env:BASALT_MODEL_PATH = 'C:/AI/models/qwen4-basalt-072/Qwen4-35B-A3B-NVFP4.basalt'
$env:BASALT_PYTHON = 'C:/AI/tools/basalt-sdk/venv/Scripts/python.exe'
./scripts/start_qwen4_basalt_local.ps1 -Profile agents
```

Other profiles: `-Profile fast-decode` (MTP drafter, 4 slots), `-Profile long`
(262 144 context, NVFP4 KV), `-Profile precision` (MXFP8 pack). The listener is
loopback-only, `127.0.0.1:9950`.

**3. Verify the server** — HTTP only, no GPU work of their own:

```powershell
python scripts/check_qwen4_basalt_contracts.py --out C:/AI/results/contracts.json
python scripts/bench_qwen4_basalt_http.py --mode concurrency --clients 1 4 8 16 `
  --out C:/AI/results/concurrency.json
```

**4. Reproduce the cold row** — the strict `--community` preset, one fresh engine
process per measurement:

```powershell
& 'C:/AI/tools/basalt-qwen4-n1x/bin/basalt-bench.exe' `
  --model C:/AI/models/qwen4-basalt-072/Qwen4-35B-A3B-NVFP4.basalt `
  --community --submitter YOUR_NAME --power-label 140 `
  --community-dir C:/AI/results/community
```

`--power-label` is required on an integrated GPU: the GB10 has no power limit of
its own, and the row records the system's instead. On this laptop the row used to
fail before that — see the next section.

## Fixed here: the `--community` row on an integrated GPU

On Windows the GB10 reports its PCI bus as `000F:01:00.0` while NVML stores the
same card as `0000000F:01:00.0`; `nvmlDeviceGetHandleByPciBusId_v2` refuses the
short form, so every sub-test ran and the final JSON write died with
`NVML could not read the GPU at 000F:01:00.0`. NVML also reports the card's
memory as the host's (65 536 MiB here), so the row classified it as discrete and
then refused `--power-label`.

[`patches/bench-nvml-single-gpu.patch`](patches/bench-nvml-single-gpu.patch)
fixes `src/program/bench_main.cpp`: it normalises the PCI domain to eight hex
digits, falls back to the only GPU NVML enumerates (never an NPU), and treats a
card as integrated when its memory is the machine's and it has no power limit.

Verified on this host with the patched `basalt-bench.exe`: the same `--community`
run that used to end in that error now exits `0` and writes
`runs/qwen4-35b-a3b/<id>.json`.

## Platform

| Component | Configuration |
|---|---|
| System | Lenovo RTX Spark N1X, NVIDIA GB10, 48 SMs, `sm_121`, 64 GiB unified |
| OS | Windows 11 ARM64 |
| Driver / CUDA | 621.47 / CUDA Toolkit 13.5.37 |
| Engine | Basalt `n1x/v075-radar-opt`, build `601c0a7455` |
| Primary model | Qwen4-35B-A3B, NVFP4 pack, KV `int8`, DFlash2 `--spec 8` |

DGX Spark results on Linux ARM64 are a different platform and do not establish
RTX Spark Windows performance.

## Upstream

- **PR #1985** (open) proposes retiring the `windows-11-arm` CI job; the port
  itself stays. Answered with the N1X evidence in `#issuecomment-7555576971`.
- **PR #2085** (open, ready for review) replaces a copy in
  `dense_tc_parity.cpp` with `cudaMemcpyAsync`; the `0xff` mismatch reproduces
  through a raw `cudaMemcpy` and disappears with the async copy, which puts the
  fault in the harness, not in `native_mmvq.cu`.
- The flags above are local (`n1x/...` branches) until they are proposed.

## Attribution

- [**`jesdga95/basalt`**](https://github.com/jesdga95/basalt) — the engine and its
  launch interface.
- [**`bonellisystems/Qwen4-35B-A3B-1x-DGX-Spark`**](https://github.com/bonellisystems/Qwen4-35B-A3B-1x-DGX-Spark)
  — lossless GB10 kernel ideas, ported and validated here for N1X.
- [**`Blackwellboy/qwen4-be-spark`**](https://github.com/Blackwellboy/qwen4-be-spark)
  — the opt-in `df_fp4` and `tile_min` experiments.
- [**`AtomicChat/Qwen4-35B-A3B-Pi-LoRA`**](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Pi-LoRA)
  — the optional adapter converted by `scripts/convert_pilora_to_basalt.py`; no
  adapter weights are redistributed.

Measurements are reported as they were taken. Where a number comes from someone
else, the row says so; where a result is Linux, it is not presented as Windows.
