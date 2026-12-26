# WiFo-MiWorld inference release

This folder contains two trained WiFo-MiWorld models from the original 4090 experiments.

| Variant | Original project | Model path |
| --- | --- | --- |
| WiFo-MiWorld-WJ | `MiSAC-World-wajepa` | `weights/wj_model.pt` |
| WiFo-MiWorld-VS | `Vista_SSDMoE_Pretrain_WM` | `weights/vs_model.pt` |

WJ uses SS-DMoE with the WA-JEPA scene-flow backbone. VS uses SS-DMoE with the VaViM-S feature backbone and independent GPS tokens. The published files preserve the trained task heads and diffusion weights of their respective projects. The native CSI head predicts CSI tokens. CSI token NMSE measures error in that representation.

## Run inference

Install Git LFS to fetch the checkpoints. Install a PyTorch build compatible with your hardware, then run `python -m pip install -r requirements.txt`.

The `data/` directory contains byte-for-byte copies of the original `hierarchical_custom_start_0920` training, validation, and test shards for the first eight subsets in their original order. The per-subset splits and original normalization statistics are preserved. The package includes 8,400 training windows, 1,800 validation windows, and 1,800 test windows. Pass `--data-dir data` for the packaged benchmark.

```bash
python infer.py --model wj --data-dir data --output-dir results/wj --device cuda:0 --test-gps-noise-m 2.5 --eval-seed 20260818 --batch-size 8 --sample-steps 50
python infer.py --model vs --data-dir data --output-dir results/vs --device cuda:0 --test-gps-noise-m 2.5 --eval-seed 20260818 --batch-size 8 --sample-steps 50
```

Both commands evaluate three historical observations and five future steps. Each model writes native per-subset and per-horizon metrics to `results/<model>/metrics.json` and `metrics.csv`. For identical test coverage, provide the same `--subsets` to both commands. `--basic-metrics` reports PSNR, SSIM, ADE, FDE and CSI token NMSE. Omit it to also compute frame FID and LPIPS. Use `--max-windows` to cap each subset for a smoke test.

The native checkpoints and their dependencies are listed with SHA-256 hashes in `weights/manifest.json`. Use Git LFS to distribute `weights/*.pt` and the data shards. WA-JEPA notices are under `wj/vendor/WA-JEPA/`. VaViM-S code and pretrained model terms are included under `vs/`.

The packaged subset identifiers are D1 through D8, in the original evaluation order.
