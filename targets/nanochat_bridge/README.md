# `nanochat_bridge` — Running Kensho over `karpathy/autoresearch`

This cartridge wraps an existing [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch) checkout with Kensho's falsification-driven ratchet (MDL complexity gate, Valley-Crossing Leases, Horizon Scaling Slope, Two-Chamber Holdout Rollback, and compiled `laws.md`).

## Setup

1. Ensure you have a working checkout of `karpathy/autoresearch` with data prepared (`uv run prepare.py`).
2. To enable true Two-Chamber (`dev` vs `holdout`) overfitting detection in `prepare.py`, split the validation shard deterministically by `os.environ.get("KENSHO_CHAMBER", "dev")` (for example, even validation batches for `dev` and odd validation batches for `holdout`), then record its SHA-256 hash:
   ```bash
   export AUTORESEARCH_DIR=/path/to/autoresearch
   export AUTORESEARCH_PREPARE_SHA256=$(sha256sum "$AUTORESEARCH_DIR/prepare.py" | awk '{print $1}')
   ```
3. Stage `train.py` as your mutable Kensho genome and seal the workspace:
   ```bash
   mkdir -p workspace/nanochat_bridge
   cp targets/nanochat_bridge/oracle_target.py workspace/nanochat_bridge/oracle_target.py
   cp "$AUTORESEARCH_DIR/train.py" workspace/nanochat_bridge/genome.py

   kensho init \
     --oracle workspace/nanochat_bridge/oracle_target.py \
     --genome workspace/nanochat_bridge/genome.py \
     --budget 300 \
     --audit-every 3
   ```
4. Point your coding agent at `program.md` and `laws.md`. The agent edits `workspace/nanochat_bridge/genome.py` and runs `kensho eval --hypothesis "..."`.
