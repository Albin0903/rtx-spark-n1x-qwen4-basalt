# Qwen4 + Basalt on RTX Spark N1X (Windows ARM64)

Reproducible launch, validation, and measurement helpers for the Basalt
`v0.7.3-n1x` N1X configuration (supersedes `v0.7.2-opt`). No model weights,
adapters, runtime logs, or machine-specific records are included.

## Tested platform

| Component | Configuration |
|---|---|
| System | Lenovo RTX Spark N1X, NVIDIA GB10, 48 SMs, compute capability `sm_121` |
| OS | Windows 11 ARM64, build `28000.3365` |
| Driver / CUDA | NVIDIA driver `621.47`; CUDA Toolkit `13.5.37` |
| Visible system memory | 64 GiB |
| Engine | Basalt `v0.7.3-n1x` local build, branch `n1x/v073-rd`, source base `05f3039c04`; the embedded version string still reports `0.7.2` / `914ad9eb78-dirty` |
| Local binary SHA-256 | `2624561689818b18df86a3d0cfb4f503336342409d44fe862bc52b25dac0391e` |
| Primary model artifact | Qwen4-35B-A3B, NVFP4 pack (7/12 release pack) |
| Report measurement / collection dates | 2026-12-09 / 2026-12-09 |

These are reported local results for this Windows ARM64 system. DGX Spark
results on Linux ARM64 are a separate platform and do not establish RTX Spark
Windows support or performance.

## v0.7.3-n1x spot check (2026-12-09)

Counters read from `/metrics` of one running instance on this host
(`--kv int8 --max-context 131072 --drafter dflash2 --spec 8 --ple-io ram
--exp gdn_fold=1 --max-running 4 --release-vram-commit
--conversation-cache-mib 16384`) after 12 requests:

- 212,368 prompt tokens submitted, 179,154 of them (84.4%) served from the
  prefix cache, 96% on the largest single prompt;
- 12,811 generated tokens for 108 s of engine time;
- decode median 132.1 tok/s, max 165.6 tok/s;
- one 30,884-token prompt produced 9,259 tokens in 64 s at 145.9 tok/s with a
  0.54 s first-token latency.

One host, one session, no repeat protocol: this is a build sanity check, not a
comparable score.

## Upstream status (2026-12-09)

- **PR #1985** (open): proposes retiring the `windows-11-arm` CI job and
  archiving the Windows ARM64 path; the `30ab1c03` port itself stays. We
  answered with the N1X evidence in `#issuecomment-7555576971`.
- **PR #2085** (open, ready for review): replaces the copy in
  `dense_tc_parity.cpp` with `cudaMemcpyAsync`. The `0xff` mismatch
  (`512 OK / 1024 zero / 1536 zero / 2048 OK`) reproduces through a raw
  `cudaMemcpy` and disappears with `cudaMemcpyAsync` (`5/5 PASS`), which puts
  the fault in the test harness rather than in `native_mmvq.cu`.
- Local-only work not yet proposed upstream: `gdn_fold`, `w8a8_vhead`,
  `dense_sk`, `moe_tile`, `qsa_prompt_union`, `qsa_topk_part`, and the
  No-Loan prefill tiling.

## Four operating profiles

The profile defaults below are launch settings. The score columns are from
explicitly identified campaign runs; they are not promises for another host,
pack, driver, or software revision.

| Profile | Launch configuration | Measured task and result |
|---|---|---|
| `agents` | NVFP4, DFlash2, `--spec 8`, KV INT8, 16 slots, 131K context, PLE in RAM | Decode prompts: 136.4 conversation / 301.8 structured / 102.3 prose tok/s; prefill 7,337 tok/s at 16K and 7,069 tok/s at 32K; 14/14 HTTP contracts |
| `fast-decode` | NVFP4, MTP drafter, KV INT8, 4 slots, 131K context | Same decode fixtures: 146.0 / 304.8 / 117.7 tok/s; greedy outputs were bit-exact against the reference |
| `long` | NVFP4, KV NVFP4, 4 slots, 262,144 context | Long-context retrieval: 197,429 input tokens and 12/12 key-recall checks; prefill 7,584 tok/s at 32K, 7,363 at 64K, and 7,111 at 128K |
| `precision` | MXFP8 pack; the reported fast variant used MTP, KV INT8, and PLE in RAM | Decode fixtures: 117.9 / 218.7 / 105.4 tok/s; prefill 5,192 tok/s at 16K; 5/6 Pi/Hermes harness scenarios passed |

The decode columns are conversation / structured / prose. The precision
figures are for the explicit `-Kv int8 -PleIo ram -Drafter mtp` variant, not
the default precision profile. The campaign also tested the optional runtime
Pi-LoRA overlay: 124.2 / 300.4 / 104.3 tok/s and 18/18 schedule assertions.

## Long-context agentic validation (54 tasks, 0 / 64K / 114K)

All three variants were also tested on a deterministic multi-file coding suite
(6 tickets × 3 prompt depths: `0`, `65,536`, and `114,688` tokens = 18 tasks per
variant, `T=0`, `reasoning_effort=low`, `max_tokens=4096`, 131K context,
`--ple-io ram`, `KV int8`, DFlash2):

| Variant (`Basalt v0.7.2-opt`) | Score (`0 / 64K / 114K`) | Loops / Err | Real decode (Prometheus) | DFlash2 accept | Median 1st-turn (`0 / 64K / 114K`) |
|---|---|---:|---:|---:|---|
| **`nvfp4-base`** | `6/6` · `6/6` · `6/6` (**18/18**) | `0 / 0` | **218.0 tok/s** | 77.5% | `0.68 s` / `10.68 s` / `18.69 s` |
| **`nvfp4-pilora`** (FP32 L39) | `6/6` · `6/6` · `6/6` (**18/18**) | `0 / 0` | **208.4 tok/s** (−4.4%) | 76.5% | `0.67 s` / `0.82 s*` / `18.66 s` |
| **`mxfp8-pleram`** (54.0 GiB) | `6/6` · `6/6` · `6/6` (**18/18**) | `0 / 0` | **169.0 tok/s** | **78.5%** | `0.78 s` / `13.34 s` / `23.15 s` |

*\*At 64K on `nvfp4-pilora`, Basalt's disk conversation cache restored 392,533
shared-prefix tokens in 0.267 s; cold 114K first-turn latency is identical
(18.66 s vs 18.69 s). On the separate `hermes-schedule` task, raising
`--max-output-tokens` from 2048 to 4096 with `--ple-io ram` eliminated the
initial MXFP8 timeout (127.9 s, 0 length stops, 0 tool errors).*

## The “95 tok/s ceiling” is not a hardware limit

Treat a single community number near 95 tok/s as one workload result, not a
device ceiling. Throughput changes with the prompt/task, model pack,
quantization, drafter, PLE placement, warm/cold state, concurrency, and
measurement method.

For a reproducible public comparison, first use Basalt's strict cold
`--community` preset without extra runtime overrides. On this N1X the measured
weighted decode result was **205.1 tok/s** (130.7 conversation, 285.6
structured, 93.6 prose), with 5,577 tok/s at 16K and 6,040 tok/s at 65K
prefill. The reference DGX Spark Linux result was 181.5 weighted tok/s, but is
not the same platform. The daily `agents` profile is a different, explicitly
optimized run (`--ple-io ram` and DFlash2), reaching 301.8 structured tok/s;
do not compare that number as if it were the strict community preset.

Suggested comparison procedure:

1. Record the exact Basalt commit, model pack and SHA-256, CUDA/driver, OS,
   profile, context, KV type, PLE mode, concurrency, and cold/warm state.
2. Run the same documented preset and task mix on each system. Keep
   `--community` results separate from custom overrides.
3. Report conversation, structured, and prose rates individually as well as
   the weighted aggregate. Record prefill as a separate task.
4. Repeat measurements and retain the output outside this public source tree.

## Setup and usage

Prerequisites: a Basalt checkout built for Windows ARM64, an ARM64 Python
environment containing the Basalt `serve` package, CUDA 13.5 runtime DLLs,
and locally acquired model/adapter files. These scripts do not install
dependencies, download weights, or start automatically except for the
explicit launch script.

The launcher defaults to generic `C:/AI/...` paths. Override them with
parameters or environment variables:

```powershell
$env:BASALT_SERVER_DIR = 'C:/AI/tools/basalt-qwen4-n1x'
$env:BASALT_MODEL_PATH = 'C:/AI/models/qwen4-basalt-072/Qwen4-35B-A3B-NVFP4.basalt'
$env:BASALT_PYTHON = 'C:/AI/tools/basalt-sdk/venv/Scripts/python.exe'
$env:BASALT_CUDA_ROOT = 'C:/AI/tools/basalt-sdk/cuda'
./scripts/start_qwen4_basalt_local.ps1 -Profile agents
./scripts/start_qwen4_basalt_local.ps1 -Profile fast-decode
./scripts/start_qwen4_basalt_local.ps1 -Profile long
./scripts/start_qwen4_basalt_local.ps1 -Profile precision
```

Set `BASALT_MXFP8_MODEL` to override the precision profile's model path.
`-PiLora` accepts a locally generated adapter binary. The default listener is
loopback-only (`127.0.0.1:9950`).

Validate a running server or collect an HTTP benchmark explicitly:

```powershell
python scripts/check_qwen4_basalt_contracts.py --out C:/AI/results/contracts.json
python scripts/bench_qwen4_basalt_http.py --mode concurrency --clients 1 4 8 `
  --out C:/AI/results/concurrency.json
```

Both tools only make HTTP requests to the configured endpoint. Do not run
them while another GPU workload owns the device.

## Pi-LoRA conversion

`scripts/convert_pilora_to_basalt.py` converts the public
`AtomicChat/Qwen4-35B-A3B-Pi-LoRA` adapter files into the Basalt layer-39
binary format. The input adapter is FP32 and targets the layer-39
`q_proj`/`v_proj` projections. The output is a model artifact and is ignored
by Git; do not add adapter weights to this repository.

```powershell
python scripts/convert_pilora_to_basalt.py `
  --input-dir C:/AI/models/qwen4-pi-lora `
  --output C:/AI/models/qwen4-pi-lora/pilora_l39.bin
```

The converter uses only Python's standard library. It validates adapter
metadata, tensor names, shapes, FP32 dtype, and byte ranges before writing the
Basalt header followed by tensors in the exact `Aq, Bq, Av, Bv` order.

## Reproducible Windows ARM64 build

Use an **ARM64 Visual Studio Developer PowerShell** with MSVC, CMake 3.24+,
Ninja, and CUDA Toolkit 13.5 available. The script refuses a non-ARM64 Visual
Studio target or a CUDA compiler other than 13.5.

```powershell
$env:BASALT_SOURCE_DIR = 'C:/AI/tools/basalt-v072-source'
$env:CUDA_PATH = 'C:/AI/tools/basalt-sdk/cuda'
./scripts/build_basalt_win_arm64.ps1
```

It configures `Release`, Ninja, `BASALT_MODELS=all`, testing enabled, and
`CMAKE_CUDA_ARCHITECTURES=121`, then builds. The script does not launch the
engine or run GPU tests.

## Attribution and scope

- **Basalt**: this configuration and its launch/runtime interface are based
  on [`jesdga95/basalt`](https://github.com/jesdga95/basalt), version 0.7.2.
- **`bonellisystems`**: selected lossless GB10 kernel ideas were ported and
  validated for this N1X configuration; see
  [`bonellisystems/Qwen4-35B-A3B-1x-DGX-Spark`](https://github.com/bonellisystems/Qwen4-35B-A3B-1x-DGX-Spark).
- **`Blackwellboy`**: the opt-in `df_fp4` and `tile_min` experimental flags
  were adapted from
  [`Blackwellboy/qwen4-be-spark`](https://github.com/Blackwellboy/qwen4-be-spark).
- **`AtomicChat`**: the optional adapter is from
  [`AtomicChat/Qwen4-35B-A3B-Pi-LoRA`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Pi-LoRA).
  No adapter weights are redistributed here.

The measured static-fusion delta RMS was `2.385e-5`, below the effective
`dense_i8` quantization step in the tested pack; no INT8 codes changed in that
test. The runtime FP32 hook therefore applies the layer-39 Q/V update without
merging it into the quantized weights. These are campaign-specific findings,
not universal claims about other LoRAs or packs.
