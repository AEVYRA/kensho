"""Evidence-linked domain theory validator (`laws.md`).

Prevents both context rot (via a hard UTF-8 byte ceiling) and hallucinated theory
(every `[CONFIRMED]` and `[FALSIFIED]` law must cite real trial IDs in the ledger
whose empirical outcomes match the claim polarity).
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from pathlib import Path
from typing import Any

MAX_LAWS_BYTES = 16_384

LAW_PATTERN = re.compile(
    r"^\s*-\s*\[(?P<kind>CONFIRMED|FALSIFIED)\]\s+"
    r"(?P<law_id>[A-Za-z0-9_.-]+)\s*:\s*"
    r"(?P<statement>.+?)\s*"
    r"\(evidence:\s*(?P<evidence>[^)]+)\)\s*$"
)
TRIAL_REF_PATTERN = re.compile(r"\btrial-\d{4,}\b")

POSITIVE_VERDICTS = frozenset({"BASELINE", "KEPT", "LEASE_MERGED", "VERIFIED_ANCHOR"})
NEGATIVE_VERDICTS = frozenset({"DISCARDED", "LEASE_PRUNED", "HOLDOUT_ROLLBACK", "CRASHED"})


@dataclass(frozen=True)
class LawEntry:
    kind: str
    law_id: str
    statement: str
    evidence_trials: tuple[str, ...]
    line_no: int


def parse_laws(text: str) -> list[LawEntry]:
    entries: list[LawEntry] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        m = LAW_PATTERN.match(line)
        if not m:
            continue
        refs = tuple(TRIAL_REF_PATTERN.findall(m.group("evidence")))
        entries.append(
            LawEntry(
                kind=m.group("kind"),
                law_id=m.group("law_id"),
                statement=m.group("statement").strip(),
                evidence_trials=refs,
                line_no=idx,
            )
        )
    return entries


def verify_laws(
    laws_path: Path,
    ledger_records: list[dict[str, Any]],
    *,
    max_bytes: int = MAX_LAWS_BYTES,
) -> dict[str, Any]:
    errors: list[str] = []
    if not laws_path.is_file():
        return {"ok": False, "errors": [f"Missing laws file: {laws_path}"], "confirmed": 0, "falsified": 0}

    raw = laws_path.read_bytes()
    size_bytes = len(raw)
    if size_bytes > max_bytes:
        errors.append(
            f"laws.md exceeds memory ceiling ({size_bytes} > {max_bytes} bytes); "
            f"synthesize and compress redundant findings instead of appending raw logs."
        )

    text = raw.decode("utf-8", errors="replace")
    entries = parse_laws(text)
    by_trial: dict[str, dict[str, Any]] = {
        str(rec["trial_id"]): rec for rec in ledger_records if "trial_id" in rec
    }

    # Determine trials invalidated by a subsequent HOLDOUT_ROLLBACK
    rolled_back_trials: set[str] = set()
    for rec in ledger_records:
        if rec.get("verdict") == "HOLDOUT_ROLLBACK":
            for tid in rec.get("invalidated_trials", ()):
                rolled_back_trials.add(str(tid))

    seen_ids: set[str] = set()
    confirmed_count = 0
    falsified_count = 0

    for entry in entries:
        if entry.law_id in seen_ids:
            errors.append(f"Line {entry.line_no}: duplicate law ID '{entry.law_id}'")
        seen_ids.add(entry.law_id)

        if not entry.evidence_trials:
            errors.append(
                f"Line {entry.line_no} ({entry.law_id}): missing trial-XXXX citation in (evidence: ...)"
            )
            continue

        missing = [t for t in entry.evidence_trials if t not in by_trial]
        if missing:
            errors.append(
                f"Line {entry.line_no} ({entry.law_id}): unknown trial reference(s): {', '.join(missing)}"
            )
            continue

        if entry.kind == "CONFIRMED":
            confirmed_count += 1
            rolled = [t for t in entry.evidence_trials if t in rolled_back_trials]
            if rolled:
                errors.append(
                    f"Line {entry.line_no} ({entry.law_id}): CONFIRMED law cites trial(s) later invalidated "
                    f"by holdout rollback: {', '.join(rolled)}"
                )
            has_pos = any(by_trial[t].get("verdict") in POSITIVE_VERDICTS for t in entry.evidence_trials)
            if not has_pos:
                errors.append(
                    f"Line {entry.line_no} ({entry.law_id}): CONFIRMED law must cite at least one accepted trial "
                    f"({sorted(POSITIVE_VERDICTS)})"
                )
        else:
            falsified_count += 1
            has_neg = any(by_trial[t].get("verdict") in NEGATIVE_VERDICTS for t in entry.evidence_trials)
            if not has_neg:
                errors.append(
                    f"Line {entry.line_no} ({entry.law_id}): FALSIFIED boundary must cite at least one rejected/"
                    f"rolled-back trial ({sorted(NEGATIVE_VERDICTS)})"
                )

    return {
        "ok": len(errors) == 0,
        "bytes": size_bytes,
        "max_bytes": max_bytes,
        "confirmed": confirmed_count,
        "falsified": falsified_count,
        "errors": errors,
    }


DEFAULT_LAWS_TEMPLATE = """# Domain Laws & Falsified Boundaries (`laws.md`)

> Compact scientific memory compiled across autonomous experiments (`<= 16 KB`).
> Every law MUST cite verifiable ledger IDs: `(evidence: trial-0001)`.
> Keep only load-bearing structural invariants and sharp negative boundaries.

## Confirmed Invariants

<!-- Example: - [CONFIRMED] L-01: Higher-order backoff lowers val_bpb without tail divergence (evidence: trial-0002) -->

## Falsified Boundaries & Dead Ends

<!-- Example: - [FALSIFIED] F-01: Unsmoothed order-5 table overfits within 3s budget and bloats AST (evidence: trial-0003) -->
"""
