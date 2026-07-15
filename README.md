# dgx-spark-vllm-flashinfer

A small, runnable walkthrough of two things that make `vllm serve` crash on an **NVIDIA DGX Spark (GB10)** when serving an NVFP4 model with the flashinfer backend — and the one-line fix for each.

Run [`vllm-gb10-demo.sh`](vllm-gb10-demo.sh) inside the Spark and it prints a status line for every step, framing each problem as a **BAD** case and its **GOOD** fix.

## The two gotchas

**1. flashinfer JIT-compiles a CUTLASS FP4 kernel on first use, and cold it outlasts vLLM's startup watchdog.**
- On the first FP4 GEMM, flashinfer builds `fp4_gemm_cutlass_sm120` with nvcc (~70s on the GB10).
- That build runs *during* engine startup, on top of ~110s of weight load + `torch.compile`.
- vLLM's startup/execute-model watchdog fires and SIGINTs the engine core mid-build → `ninja: build stopped: interrupted by user` (exit 130) → `Engine core initialization failed`.
- `has_flashinfer_b12x_gemm() == True` does **not** save you — that only checks the Python path; the kernel is still compiled on demand.
- **Fix:** warm the JIT cache once, before `vllm serve`:
  ```bash
  python -c "from flashinfer.gemm.gemm_base import get_gemm_sm120_module_cutlass_fp4 as f; f()"
  ```

**2. On the GB10, "GPU memory" *is* system RAM (unified), so a high `--gpu-memory-utilization` OOMs the shared pool.**
- vLLM assumes GPU memory is separate and sizes the KV cache as `utilization × total`.
- At `0.92` on a ~120 GiB Spark it targets ~110 GiB, leaving almost nothing for the OS. When the KV cache is actually allocated the driver returns `NVRM: NV_ERR_NO_MEMORY` and the process is SIGKILLed (exit 137).
- **Fix:** leave real headroom — `--gpu-memory-utilization 0.6` (tune upward from there). Even `0.6` yields a multi-million-token KV cache here.

Recommended launch on the Spark:
```bash
vllm serve <model> --moe-backend flashinfer_b12x \
    --gpu-memory-utilization 0.6 --max-model-len 65536
```

## Running the demo

Copy the script onto your Spark and run it. Fast and read-only by default — it warms the flashinfer cache and prints the memory math; no server, no model download:
```bash
./vllm-gb10-demo.sh
```

If vLLM lives in a virtualenv, point the script at it:
```bash
VENV=~/.venv ./vllm-gb10-demo.sh
```

Set `RUN_SERVE=1` to also boot a real server with the GOOD settings as end-to-end proof (loads the model, ~5 min).

### Knobs (env vars)

| Var | Default | Meaning |
| --- | --- | --- |
| `MODEL` | `unsloth/Qwen3.6-27B-NVFP4` | model to reference in the printed commands / live serve |
| `VENV` | *(unset)* | path to a vLLM + flashinfer virtualenv; unset uses `python3` on `PATH` |
| `PORT` | `8000` | port for the optional live serve |
| `GOOD_UTIL` / `BAD_UTIL` | `0.6` / `0.92` | the two `--gpu-memory-utilization` values shown |
| `RUN_SERVE` | `0` | `1` boots a real server for the GOOD case |

## Limitations

- **Specific to the GB10 + flashinfer FP4 path.** Lesson 1 targets `get_gemm_sm120_module_cutlass_fp4` (sm_121 / CUTLASS FP4); on other GPUs or non-flashinfer backends it skips itself. Not everyone needs flashinfer — this is only for those who do.
- **Lesson 1 clears the flashinfer cache** for that one kernel to force a cold build, then re-warms it. It leaves your cache warm, but it does delete and rebuild that op.
- **The memory numbers are approximate.** The weights estimate (~21 GiB) and the utilization math illustrate the failure; actual KV size depends on model, dtype, and context length.
- **The BAD memory command is printed, not run.** Deliberately OOMing unified memory can, on some units, wedge the GPU hard enough to need a power cycle — so the script never triggers it for you.
- **Version-sensitive.** The flashinfer entrypoint and vLLM timeout behaviour can move between releases. Verified with vLLM `0.25.1`, flashinfer `0.6.13`, torch `2.11.0+cu130`, driver `580.159.03` on GB10.
