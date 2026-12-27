# WiFo-MiWorld

> **News:** The WiFo-MiWorld paper has been accepted by the *Journal of Communications and Information Networks (JCIN)* and selected as the cover article for this issue. The paper is available on [arXiv](https://arxiv.org/abs/2612.04901).

WiFo-MiWorld is a multimodal sensing and communication world model for future RGB, CSI, and vehicle trajectory prediction. This release provides inference code and trained checkpoints for two variants.

| Variant | Backbone | Checkpoint |
|---|---|---|
| WJ | SS-DMoE + WA-JEPA scene-flow | `weights/wj_model.pt` |
| VS | SS-DMoE + VaViM-S | `weights/vs_model.pt` |


## Download data and weights

The data shards and model weights are hosted on Hugging Face.

[https://huggingface.co/pku-pcni-lab/WiFo-MiWorld](https://huggingface.co/pku-pcni-lab/WiFo-MiWorld)

Install the Hugging Face CLI and download the files into this project directory.

```bash
pip install -U huggingface_hub
huggingface-cli download pku-pcni-lab/WiFo-MiWorld \
  --local-dir . --repo-type model
```

The package contains the D1--D8 benchmark shards, normalization statistics, model checkpoints, and frozen backbone dependencies.

## Installation

```bash
python -m pip install -r requirements.txt
```

Use a PyTorch build that matches your CUDA version. The experiments were run on NVIDIA RTX 4090 GPUs with 48 GB memory.

## Run inference

Run the WJ model with the packaged benchmark.

```bash
python infer.py \
  --model wj \
  --data-dir data \
  --output-dir results/wj \
  --device cuda:0 \
  --test-gps-noise-m 1.0 \
  --eval-seed 20260818 \
  --batch-size 8 \
  --sample-steps 50
```

Run the VS model with the same protocol.

```bash
python infer.py \
  --model vs \
  --data-dir data \
  --output-dir results/vs \
  --device cuda:0 \
  --test-gps-noise-m 1.0 \
  --eval-seed 20260818 \
  --batch-size 8 \
  --sample-steps 50
```

For a quick smoke test, add `--max-windows 8 --basic-metrics`. Remove `--basic-metrics` to also calculate FID and LPIPS.

Each run evaluates three historical observations and predicts five future steps. Results are written to:

```text
results/<model>/metrics.json
results/<model>/metrics.csv
```

The metrics include PSNR, SSIM, LPIPS, FID, GPS error, ADE, FDE, GPS RMSE, and CSI token NMSE.

## Repository layout

```text
infer.py          Inference entry point
data/             Benchmark data and statistics
weights/          Model and backbone checkpoints
wj/               WJ model implementation
vs/               VS model implementation
results/          Example logs and evaluation results
```

The packaged subsets are named `D1` through `D8`. Checkpoint hashes are recorded in `weights/manifest.json`.

## License and citation

Please keep the original licenses and notices under `wj/vendor/WA-JEPA/` and `vs/` when redistributing the code or checkpoints. Please cite the WiFo-MiWorld paper when using this release.
