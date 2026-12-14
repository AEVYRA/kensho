# `nanochat_bridge` — Running Kensho `v0.2.0` over `karpathy/autoresearch`

This cartridge wraps an existing [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch) checkout with Kensho's falsification-driven ratchet (Two-Stage Paired CRN gate, AST MDL complexity penalty, Valley-Crossing Leases, Horizon Scaling Slope, Three-Chamber `Thresholdout` + one-shot `Exam`, and executable `laws.md` predicates).

## Setup

1. Ensure you have a working checkout of `karpathy/autoresearch` with data prepared (`uv run prepare.py`).
2. To enable true Three-Chamber (`dev`, `holdout`, and post-freeze `exam`) generalization protection in `prepare.py`, partition the validation shard deterministically into **three disjoint subsets** by `os.environ.get("KENSHO_CHAMBER", "dev")` (for example, `batch_idx % 3 == 0` for `dev`, `batch_idx % 3 == 1` for `holdout`, and `batch_idx % 3 == 2` for `exam`), then record its mandatory SHA-256 hash:
   ```bash
   export AUTORESEARCH_DIR=/path/to/autoresearch
   export AUTORESEARCH_PREPARE_SHA256=$(sha256sum "$AUTORESEARCH_DIR/prepare.py" | awk '{print $1}')
   ```
3. Stage `train.py` as your mutable Kensho genome and seal the workspace (`oracle_target.py` automatically restores `$AUTORESEARCH_DIR/train.py` after each evaluation so rejected mutations never leave the external checkout dirty):
   ```bash
   mkdir -p workspace/nanochat_bridge
   cp targets/nanochat_bridge/oracle_target.py workspace/nanochat_bridge/oracle_target.py
   cp "$AUTORESEARCH_DIR/train.py" workspace/nanochat_bridge/genome.py

   kensho init \
     --oracle workspace/nanochat_bridge/oracle_target.py \
     --genome workspace/nanochat_bridge/genome.py \
     --budget 300 \
     --paired-seeds 42,43,44 \
     --audit-every 3 \
     --require-law-predicates
   ```
4. Point your coding agent at `program.md` and `laws.md`. The agent edits `workspace/nanochat_bridge/genome.py`, iterates via `kensho eval --hypothesis "..."`, verifies Popperian laws via `kensho verify-laws --require-predicates`, and runs one-shot `kensho exam` after freezing.
