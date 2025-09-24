# Concurrency-llamaMIG

Reproduction materials for the H200 MIG 3/7 vLLM throughput study (September 24, 2025). It covers MIG setup, vLLM launch parameters, and benchmarking artifacts for `meta-llama/Llama-3.2-3B-Instruct` using three 3g.71 GB slices on a single H200 SXM5.

## Contents
- `scripts/bench.py` – Python load generator used for all measurements.
- `results/` – JSON, Markdown, and raw console output from the load tests.
- `docs/report.md` – One-page summary of the environment, configs, and key findings.
- `patches/vllm-interface-mig-uuid.patch` – Minimal patch required for vLLM 0.10.2 to accept MIG UUIDs in `CUDA_VISIBLE_DEVICES`.

## Prerequisites
- Shadeform (or equivalent) H200 SXM instance with MIG support and CUDA 12.4 drivers.
- Hugging Face token with access to `meta-llama/Llama-3.2-3B-Instruct` (`HF_TOKEN` env var).
- Python 3.10+ with `pip`; install dependencies:
  ```bash
  python3 -m pip install --user -U "vllm==0.10.2" "huggingface_hub[cli]" requests
  ```

## 1. Configure MIG (3 × 1c.3g.71gb)
Enable MIG and create three compute instances carved from a single 3g.71gb GPU instance:
```bash
sudo nvidia-smi -i 0 -mig 1
# Optional: clean existing layout
# sudo nvidia-smi mig -dci -i 0 -gi <gi_id> -ci <list>
# sudo nvidia-smi mig -dgi -i 0 -gi <gi_id>

sudo nvidia-smi mig -cgi 9 -C            # create the 3g.71gb GI
# Attach three compute instances (default profile ID 0)
sudo nvidia-smi mig -gi 2 -cci 0
sudo nvidia-smi mig -gi 2 -cci 0
sudo nvidia-smi mig -gi 2 -cci 0

nvidia-smi -L
# Record the three MIG UUIDs (Device 0/1/2)
```

## 2. Patch vLLM for MIG UUIDs
Apply `patches/vllm-interface-mig-uuid.patch` inside the Python environment where vLLM is installed (adjust the site-packages path as needed):
```bash
SITE_PACKAGES=$(python3 -c "import site; print(site.getusersitepackages())")
patch -d "$SITE_PACKAGES" -p1 < patches/vllm-interface-mig-uuid.patch
```
This change makes `vllm.platforms.interface.device_id_to_physical_device_id` tolerate MIG UUIDs by defaulting to GPU 0 when `CUDA_VISIBLE_DEVICES` contains a UUID string.

## 3. Launch vLLM servers (one per MIG slice)
```bash
export HF_TOKEN=...  # ensure huggingface-cli login already performed
PORTS=(8001 8002 8003)
MIGS=(
  MIG-124f5c9e-3c0e-5b9a-9f43-b971eeb96ffe
  MIG-6400bb96-8631-5344-995f-d80322a9742c
  MIG-f7642f64-c4af-515b-9e32-7bc324a33872
)

for idx in 0 1 2; do
  CUDA_VISIBLE_DEVICES=${MIGS[$idx]} \
  vllm serve meta-llama/Llama-3.2-3B-Instruct \
    --host 127.0.0.1 --port ${PORTS[$idx]} \
    --dtype float16 \
    --max-model-len 8192 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 128 \
    --kv-cache-dtype auto \
    --kv-cache-memory=17179869184 \
    --gpu-memory-utilization=0.3 \
    --enforce-eager \
    > vllm_${PORTS[$idx]}.log 2>&1 &
done
```
Confirm each server responds:
```bash
for port in 8001 8002 8003; do
  curl -s http://127.0.0.1:$port/v1/models | jq '.["data"][0].id'
done
```

## 4. Run the Benchmark Suite
```bash
python3 scripts/bench.py
```
Outputs:
- `results/bench_output.log` – console log (also printed to stdout).
- `results/bench_results.json` – structured metrics.
- `results/bench_summary.md` – Markdown tables (generated automatically).

## 5. Results Snapshot
Key aggregate throughput numbers are recorded in `docs/report.md` and `results/bench_summary.md`. Aggregate round-robin RPS reaches ~148 at concurrency 128 and ~261 at concurrency 384 without server failures.

## Credits
Prepared by Ry/assistant pairing on 2025-09-24 with ~10 GPU-hours of Shadeform usage (credits remaining: ~19.36 at the time of handoff).
