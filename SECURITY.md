# Security Policy

## Reporting a Vulnerability

Please report suspected vulnerabilities **privately** via GitHub's
[private vulnerability reporting](https://github.com/AEVYRA/kensho/security/advisories/new)
(or, if you prefer, via a security advisory draft). Do not open a public issue
for an undisclosed vulnerability. We will acknowledge receipt as soon as we can
and keep you informed of the triage outcome.

## Scope and Trust Model

Kensho is a **research tool**, not a sandbox. `kensho eval` executes the
mutable `genome.py` that you (or your coding agent) wrote:

- The clean-room execution (ephemeral `TemporaryDirectory`, `python3 -B`,
  static AST deny-list for `_getframe` / `inspect` / `gc` / `ctypes` /
  `subprocess` / `socket`, SHA-256 sealing of the read-only oracle) protects
  the **oracle and the holdout vault** from genome-side cheating.
- It does **not** protect your machine from a malicious genome. Never run a
  genome you do not trust.
- `.kensho/holdout_vault.json` (`0600`) keeps holdout scalars and the HMAC key
  out of agent-readable receipts (`state.json`, `ledger.jsonl`, `status`).
  It is a scientific-integrity control, not an OS-level secret store.
