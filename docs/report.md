# H200 MIG 3/7 vLLM Throughput Study (September 24, 2025)

## Environment
- Provider: Shadeform (`excesssupply`, region `kansascity-usa-4`)
- Instance type: `H200_sxm5` (1× NVIDIA H200 SXM5, 16 vCPU, 200 GiB RAM)
- OS image: `ubuntu22.04_cuda12.4_shade_os`
- CUDA driver: 550.163.01, CUDA 12.4 runtime
- Python 3.10.12, vLLM 0.10.2 (pip install `--user`)

## MIG Layout
```
sudo nvidia-smi -i 0 -mig 1
sudo nvidia-smi mig -cgi 9 -C            # create MIG 3g.71gb GPU instance
sudo nvidia-smi mig -gi 2 -cci 0         # repeat 3× for compute slices
sudo nvidia-smi mig -gi 2 -cci 0
sudo nvidia-smi mig -gi 2 -cci 0
```
Result (`nvidia-smi -L`):
- `MIG-124f5c9e-3c0e-5b9a-9f43-b971eeb96ffe`
- `MIG-6400bb96-8631-5344-995f-d80322a9742c`
- `MIG-f7642f64-c4af-515b-9e32-7bc324a33872`

## vLLM Launch Command
Patched `vllm/platforms/interface.py` so MIG UUIDs map to physical GPU 0 when `CUDA_VISIBLE_DEVICES` carries a MIG UUID (patch in `patches/vllm-interface-mig-uuid.patch`).

Launch (per slice):
```
CUDA_VISIBLE_DEVICES=<MIG_UUID> vllm serve meta-llama/Llama-3.2-3B-Instruct \
  --host 127.0.0.1 --port <PORT> \
  --dtype float16 \
  --max-model-len 8192 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 128 \
  --kv-cache-dtype auto \
  --kv-cache-memory=17179869184 \
  --gpu-memory-utilization=0.3 \
  --enforce-eager
```
Ports used: 8001, 8002, 8003.

## Load Generation
- Script: `scripts/bench.py`
- Prompt: 1× instruction, 300 prompt tokens (approx) and `max_tokens=64`
- Transport: OpenAI-compatible `/v1/chat/completions`
- Requests per sweep: 200 per port; aggregate sweeps round-robin across the three ports.

## Throughput & Latency (RPS, tokens/sec, latency seconds)
See `results/bench_summary.md` for full tables. Highlights:

| Test | Concurrency | RPS | Tokens/s | p50 | p90 | Notes |
|------|-------------|-----|----------|-----|-----|-------|
| Single MIG (ports 8001–8003) | 128 | 113–115 | 11.6k | 0.92–0.94 | 1.03–1.04 | 100% success |
| Aggregate (RR across 3 ports) | 128 | 148 | 15.1k | 0.66 | 0.69 | 200/200 success |
| Aggregate (extra) | 256 | 205 | 20.9k | 0.81 | 0.82 | 300/300 success |
| Aggregate (extra) | 384 | 261 | 26.6k | 0.99 | 1.03 | 450/450 success |

Scaling remained within ~20% of ideal sum until concurrency >200, where host-side HTTP overhead dominated.

## Failure Modes & Mitigations
- **vLLM startup ValueError** (`invalid literal for int() with base 10: 'MIG-…'`): patched `device_id_to_physical_device_id` to handle MIG UUIDs (see patch file).
- **`Engine core initialization failed… free memory less than desired`**: resolved by lowering `--kv-cache-memory` to 16 GiB per slice and explicitly capping `--gpu-memory-utilization` at 0.3.
- **MIG layout persistence**: MIG config resets on host reboot; rerun the commands above or automate via boot script.

## Files
- `scripts/bench.py` – load test harness.
- `results/bench_results.json` – raw metrics.
- `results/bench_summary.md` – formatted summary tables (includes high-concurrency sweeps).
- `results/bench_output.log` – console output of the benchmarking run.
- `patches/vllm-interface-mig-uuid.patch` – MIG UUID compatibility fix for vLLM 0.10.2.

## Suggested Next Steps
1. Front the three ports with a local HTTP load balancer (nginx or Envoy) to reduce client round-tripping and tighten aggregate scaling.
2. Persist the MIG layout and server launches via systemd services or `tmux` scripts so the stack survives SSH disconnects.
3. Export Prometheus metrics from each vLLM instance to correlate host CPU usage with the RPS plateau beyond concurrency 256.
