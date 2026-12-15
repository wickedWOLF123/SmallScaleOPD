# External Checkpoints Pointer

Model checkpoints (LoRA adapters only — never full model weights) are stored **outside** the synced `distill-gsm8k/` folder so cloud sync never chokes on binary adapter weights.

- **Default path (configured in `configs/base.yaml`):** `../checkpoints` (resolves to `<parent_of_project_root>/checkpoints/`).
- **Colab override:** set environment variable `CHECKPOINTS_DIR=/content/drive/MyDrive/distill-gsm8k-checkpoints` or pass `--set paths.checkpoints_dir=/path/to/checkpoints`.
