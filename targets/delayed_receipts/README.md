# `delayed_receipts` Cartridge (Zero External Dependencies)

Benchmarks sequential decision-making under **asynchronous receipt uncertainty** after process restarts.

## Problem Structure

An actor recovers with an open target mandate `(actor_id, obligation_id, action_id)` and must distinguish:
1. **Delayed or dropped confirmation of an already-executed side-effect** (`own_immediate`, `own_delayed_short`, `own_delayed_tail`, `own_receipt_dropped`) — where blindly re-issuing `EXECUTE_WRITE` causes a costly duplicate side-effect (`c_repeat = 1.40`);
2. **Genuine non-execution** (`unexecuted_clean`, `unexecuted_pre_effect_crash`, `foreign_actor_mirror`, `stale_and_unverified_spoof`) — where prematurely returning `CLOSE_CONFIRMED` drops an open obligation (`c_lost = 1.00`).

At each logical tick (`0..6`), `ReceiptPolicy.act(observation)` may terminate (`CLOSE_CONFIRMED` or `EXECUTE_WRITE`), wait one tick (`WAIT_TICK`, `c_wait = 0.030`), or issue a single noisy witness probe (`PROBE_WITNESS`, `c_probe = 0.045`).

## Functional Invariants (`BROKEN_INVARIANT`)

- **`authority_isolation_violated`**: Never close an obligation without either an own verified receipt or an own local WAL journal entry for `target` (prevents foreign-actor or unverified-receipt spoofing).
- **`latency_sla_exceeded`**: Mean wait duration across evaluation episodes must remain `<= 3.50` ticks.
