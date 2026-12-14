"""Evidence-linked & executable falsifiable domain theory validator (`laws.md`).

Kensho v0.2.0 extends `laws.md` from trial-ID citations to Popperian executable
predicates `[check: <expr>]`:
1. Hard UTF-8 byte ceiling (`<= 16 KB`) against context rot + strict bullet syntax validation.
2. Trial ID & polarity checks (including `BROKEN_INVARIANT` and `HOLDOUT_ROLLBACK`
   invalidation propagation).
3. Safe whitelist AST predicate evaluation (`0` `eval()`/`exec()`, numeric-only arithmetic,
   bounded literal sizes, NaN rejection, and `trial_id` literal exclusion): every
   `[check: <expr>]` must evaluate to `True` on the cited empirical trial(s) AND
   must evaluate to `False` on at least one physically realizable same-polarity
   counterfactual boundary assignment (rejecting vacuous tautologies like
   `[check: 1 == 1]`, `[check: trial.dev_loss >= 0]`, or `[check: trial.invariants_ok]`).
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import math
import operator
import re
from pathlib import Path
from typing import Any

MAX_LAWS_BYTES = 16_384
_MAX_STR_LITERAL = 256
_MAX_SEQ_LITERAL = 32
_MAX_AST_DEPTH = 24

LAW_PATTERN = re.compile(
    r"^\s*-\s*\[(?P<kind>CONFIRMED|FALSIFIED)\]\s+"
    r"(?P<law_id>[A-Za-z0-9_.-]+)\s*:\s*"
    r"(?P<body_and_check>.+?)\s*"
    r"\(evidence:\s*(?P<evidence>[^)]+)\)\s*$"
)
BULLET_BRACKET_START = re.compile(r"^\s*-\s*\[")
CHECK_BRACKET_PATTERN = re.compile(r"^(?P<statement>.*?)\s*\[check:\s*(?P<predicate>.+)\]\s*$")
TRIAL_REF_PATTERN = re.compile(r"\btrial-\d{4,}\b")

POSITIVE_VERDICTS = frozenset({"BASELINE", "KEPT", "LEASE_MERGED", "VERIFIED_ANCHOR"})
NEGATIVE_VERDICTS = frozenset({"DISCARDED", "LEASE_PRUNED", "HOLDOUT_ROLLBACK", "CRASHED", "BROKEN_INVARIANT"})


class PredicateSyntaxError(ValueError):
    """Raised when a law's `[check: ...]` expression uses disallowed or unsafe Python AST constructs."""


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _check_not_nan(val: Any) -> Any:
    if isinstance(val, float) and math.isnan(val):
        raise PredicateSyntaxError("Predicate accessed undefined/NaN metric on a CRASHED trial")
    return val


class _AttrDict:
    """Read-only dot-accessible view over a normalized trial receipt dictionary."""

    def __init__(self, data: dict[str, Any]):
        self._data = dict(data)

    def get(self, key: str) -> Any:
        if key.startswith("_"):
            raise PredicateSyntaxError(f"Private attribute access forbidden in law predicate: {key}")
        if key == "trial_id":
            raise PredicateSyntaxError("Law predicates must test generalizable metrics, not 'trial_id' literals")
        if key not in self._data:
            raise PredicateSyntaxError(f"Unknown trial field '{key}' in law predicate")
        return _check_not_nan(self._data[key])


_SAFE_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}
_SAFE_CMPOPS: dict[type[ast.cmpop], Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}
_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "len": len,
}


def _normalize_trial_view(rec: dict[str, Any], baseline_rec: dict[str, Any] | None = None) -> dict[str, Any]:
    dev_loss = rec.get("dev_loss")
    eff_loss = rec.get("eff_loss")
    anc_loss = rec.get("anchor_loss")
    base_loss = (baseline_rec or {}).get("dev_loss", anc_loss)

    raw_gain = (float(anc_loss) - float(dev_loss)) if (anc_loss is not None and dev_loss is not None) else 0.0
    eff_gain = (float(anc_loss) - float(eff_loss)) if (anc_loss is not None and eff_loss is not None) else 0.0
    gain_vs_baseline = (float(base_loss) - float(dev_loss)) if (base_loss is not None and dev_loss is not None) else 0.0
    paired = rec.get("paired_gate") or {}

    return {
        "verdict": str(rec.get("verdict", "")),
        "reason": str(rec.get("reason", "")),
        "metric": str(rec.get("metric", "val_bpb")),
        "dev_loss": float("nan") if dev_loss is None else float(dev_loss),
        "eff_loss": float("nan") if eff_loss is None else float(eff_loss),
        "anchor_loss": float("nan") if anc_loss is None else float(anc_loss),
        "mdl_penalty": float(rec.get("mdl_penalty", 0.0) or 0.0),
        "raw_gain": round(raw_gain, 6),
        "eff_gain": round(eff_gain, 6),
        "gain_vs_baseline": round(gain_vs_baseline, 6),
        "horizon_slope": 0.0 if rec.get("horizon_slope") is None else float(rec["horizon_slope"]),
        "diverging_tail": bool(rec.get("diverging_tail", False)),
        "ast_nodes": int(rec.get("ast_nodes", 0) or 0),
        "code_lines": int(rec.get("code_lines", 0) or 0),
        "elapsed_s": float(rec.get("elapsed_s", 0.0) or 0.0),
        "steps": int(rec.get("steps", 0) or 0),
        "invariants_ok": bool(rec.get("invariants_ok", rec.get("verdict") != "BROKEN_INVARIANT")),
        "failed_invariants_count": len(rec.get("failed_invariants") or ()),
        "paired_mean_gain": float(paired.get("mean_eff_gain", eff_gain)),
        "paired_lcb": float(paired.get("lcb_eff_gain", eff_gain)),
        "paired_p_value": float(paired.get("p_value_one_sided", 0.0 if eff_gain > 0 else 1.0)),
    }


def _eval_ast_node(node: ast.AST, env: dict[str, Any], depth: int = 0) -> Any:
    if depth > _MAX_AST_DEPTH:
        raise PredicateSyntaxError("Law predicate exceeds maximum AST nesting depth")

    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, env, depth + 1)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            if len(node.value) > _MAX_STR_LITERAL:
                raise PredicateSyntaxError(f"String literal exceeds {_MAX_STR_LITERAL} characters")
            return node.value
        if isinstance(node.value, (bool, int, float)):
            return _check_not_nan(node.value)
        raise PredicateSyntaxError(f"Unsupported constant type in predicate: {type(node.value).__name__}")

    if isinstance(node, (ast.Tuple, ast.List)):
        if len(node.elts) > _MAX_SEQ_LITERAL:
            raise PredicateSyntaxError(f"Sequence literal exceeds {_MAX_SEQ_LITERAL} items")
        return tuple(_eval_ast_node(elt, env, depth + 1) for elt in node.elts)

    if isinstance(node, ast.Name):
        if node.id in ("True", "False"):
            return node.id == "True"
        if node.id not in env:
            raise PredicateSyntaxError(f"Unknown identifier '{node.id}' in law predicate")
        return env[node.id]

    if isinstance(node, ast.Attribute):
        target = _eval_ast_node(node.value, env, depth + 1)
        if isinstance(target, _AttrDict):
            return target.get(node.attr)
        raise PredicateSyntaxError(f"Attribute access only allowed on 'trial' or 'baseline', not {type(target).__name__}")

    if isinstance(node, ast.UnaryOp):
        op_fn = _SAFE_UNARYOPS.get(type(node.op))
        if op_fn is None:
            raise PredicateSyntaxError(f"Unsupported unary operator: {type(node.op).__name__}")
        operand = _eval_ast_node(node.operand, env, depth + 1)
        if isinstance(node.op, (ast.UAdd, ast.USub)) and not _is_number(operand):
            raise PredicateSyntaxError("Unary +/- only permitted on numeric operands")
        return _check_not_nan(op_fn(operand))

    if isinstance(node, ast.BinOp):
        op_fn = _SAFE_BINOPS.get(type(node.op))
        if op_fn is None:
            raise PredicateSyntaxError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left, env, depth + 1)
        right = _eval_ast_node(node.right, env, depth + 1)
        if not (_is_number(left) and _is_number(right)):
            raise PredicateSyntaxError("Binary arithmetic operators in law predicates require numeric operands")
        res = op_fn(left, right)
        if isinstance(res, float) and not math.isfinite(res):
            raise OverflowError("Non-finite arithmetic overflow in law predicate")
        return res

    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            for val_node in node.values:
                if not bool(_eval_ast_node(val_node, env, depth + 1)):
                    return False
            return True
        if isinstance(node.op, ast.Or):
            for val_node in node.values:
                if bool(_eval_ast_node(val_node, env, depth + 1)):
                    return True
            return False
        raise PredicateSyntaxError(f"Unsupported boolean operator: {type(node.op).__name__}")

    if isinstance(node, ast.Compare):
        left = _check_not_nan(_eval_ast_node(node.left, env, depth + 1))
        for op, comparator in zip(node.ops, node.comparators):
            cmp_fn = _SAFE_CMPOPS.get(type(op))
            if cmp_fn is None:
                raise PredicateSyntaxError(f"Unsupported comparison operator: {type(op).__name__}")
            right = _check_not_nan(_eval_ast_node(comparator, env, depth + 1))
            if not cmp_fn(left, right):
                return False
            left = right
        return True

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS or node.keywords:
            fname = node.func.id if isinstance(node.func, ast.Name) else type(node.func).__name__
            raise PredicateSyntaxError(f"Disallowed function call '{fname}' in law predicate")
        args = [_eval_ast_node(a, env, depth + 1) for a in node.args]
        return _check_not_nan(_SAFE_FUNCS[node.func.id](*args))

    raise PredicateSyntaxError(f"Disallowed AST construct '{type(node).__name__}' in law predicate")


def evaluate_law_predicate(
    predicate_src: str,
    trial_view: dict[str, Any],
    baseline_view: dict[str, Any],
) -> bool:
    try:
        tree = ast.parse(predicate_src.strip(), mode="eval")
    except SyntaxError as exc:
        raise PredicateSyntaxError(f"Invalid predicate syntax '{predicate_src}': {exc.msg}") from exc

    env: dict[str, Any] = {
        "trial": _AttrDict(trial_view),
        "baseline": _AttrDict(baseline_view),
    }
    result = _eval_ast_node(tree, env)
    if not isinstance(result, bool):
        raise PredicateSyntaxError(f"Law predicate must evaluate to a boolean, got {type(result).__name__}")
    return result


def _counterfactual_grid(base_view: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    """Physically realizable counterfactuals enforcing Popperian demarcation.

    All fields stay within physically valid domains (`dev_loss >= 0`, `ast_nodes >= 1`,
    `0 <= paired_p_value <= 1`) so physical truisms like `trial.dev_loss >= 0` or
    `trial.ast_nodes >= 0` remain True everywhere and get rejected as tautologies.

    Furthermore, same-polarity counterfactuals are restricted (`CONFIRMED` tested against
    degraded `KEPT, invariants_ok=True` states; `FALSIFIED` tested against benign `DISCARDED,
    invariants_ok=True` states) so vacuous polarity restatements like `[check: trial.invariants_ok]`
    or `[check: trial.verdict == "KEPT"]` cannot pass as domain laws.
    """
    b_loss = base_view.get("dev_loss", 5.0)
    if not math.isfinite(b_loss) or b_loss < 0.0:
        b_loss = 5.0

    if kind == "CONFIRMED":
        return [
            # Same-polarity KEPT counterfactual 1: huge valid loss, negative gain, bloated AST
            {
                **base_view,
                "verdict": "KEPT",
                "reason": "paired_crn_confirmed",
                "dev_loss": b_loss + 100.0,
                "eff_loss": b_loss + 120.0,
                "anchor_loss": b_loss,
                "mdl_penalty": 20.0,
                "raw_gain": -100.0,
                "eff_gain": -120.0,
                "gain_vs_baseline": -100.0,
                "horizon_slope": -0.5,
                "diverging_tail": True,
                "ast_nodes": 50_000,
                "code_lines": 10_000,
                "elapsed_s": 999.0,
                "steps": 1,
                "invariants_ok": True,
                "failed_invariants_count": 0,
                "paired_mean_gain": -120.0,
                "paired_lcb": -150.0,
                "paired_p_value": 0.999,
            },
            # Same-polarity KEPT counterfactual 2: high loss, zero MDL penalty, tiny AST=1
            {
                **base_view,
                "verdict": "KEPT",
                "reason": "paired_crn_confirmed",
                "dev_loss": b_loss + 50.0,
                "eff_loss": b_loss + 50.0,
                "anchor_loss": b_loss,
                "mdl_penalty": 0.0,
                "raw_gain": -50.0,
                "eff_gain": -50.0,
                "gain_vs_baseline": -50.0,
                "horizon_slope": 0.0,
                "diverging_tail": True,
                "ast_nodes": 1,
                "code_lines": 1,
                "elapsed_s": 0.001,
                "steps": 10_000,
                "invariants_ok": True,
                "failed_invariants_count": 0,
                "paired_mean_gain": -50.0,
                "paired_lcb": -60.0,
                "paired_p_value": 0.99,
            },
        ]

    # FALSIFIED laws must turn False on healthy/ideal non-failing outcomes (including a benign DISCARDED state)
    return [
        {
            **base_view,
            "verdict": "DISCARDED",
            "reason": "paired_crn_confirmed",
            "dev_loss": 0.0,
            "eff_loss": 0.0,
            "anchor_loss": b_loss,
            "mdl_penalty": 0.0,
            "raw_gain": b_loss,
            "eff_gain": b_loss,
            "gain_vs_baseline": b_loss,
            "horizon_slope": 0.25,
            "diverging_tail": False,
            "ast_nodes": 1,
            "code_lines": 1,
            "elapsed_s": 0.01,
            "steps": 1_000,
            "invariants_ok": True,
            "failed_invariants_count": 0,
            "paired_mean_gain": b_loss,
            "paired_lcb": b_loss,
            "paired_p_value": 0.0001,
        },
        {
            **base_view,
            "verdict": "KEPT",
            "reason": "paired_crn_confirmed",
            "dev_loss": max(0.0, 0.25 * b_loss),
            "eff_loss": max(0.0, 0.25 * b_loss),
            "anchor_loss": b_loss,
            "mdl_penalty": 0.0,
            "raw_gain": 0.75 * b_loss,
            "eff_gain": 0.75 * b_loss,
            "gain_vs_baseline": 0.75 * b_loss,
            "horizon_slope": 0.10,
            "diverging_tail": False,
            "ast_nodes": 100,
            "code_lines": 20,
            "elapsed_s": 0.1,
            "steps": 500,
            "invariants_ok": True,
            "failed_invariants_count": 0,
            "paired_mean_gain": 0.75 * b_loss,
            "paired_lcb": 0.50 * b_loss,
            "paired_p_value": 0.001,
        },
    ]


@dataclass(frozen=True)
class LawEntry:
    kind: str
    law_id: str
    statement: str
    predicate: str | None
    evidence_trials: tuple[str, ...]
    line_no: int


def parse_laws_with_errors(text: str) -> tuple[list[LawEntry], list[str]]:
    entries: list[LawEntry] = []
    parse_errors: list[str] = []
    in_comment = False

    for idx, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if "<!--" in stripped:
            if "-->" not in stripped:
                in_comment = True
            continue
        if in_comment:
            if "-->" in stripped:
                in_comment = False
            continue

        m = LAW_PATTERN.match(line)
        if not m:
            if BULLET_BRACKET_START.match(line):
                parse_errors.append(
                    f"Line {idx}: malformed law entry (expected `- [CONFIRMED|FALSIFIED] ID: statement "
                    f"[check: ...] (evidence: trial-XXXX)`)"
                )
            continue

        body_raw = m.group("body_and_check").strip()
        cm = CHECK_BRACKET_PATTERN.match(body_raw)
        if cm:
            stmt = cm.group("statement").strip()
            pred = cm.group("predicate").strip()
        else:
            if "[check:" in body_raw:
                parse_errors.append(f"Line {idx} ({m.group('law_id')}): malformed or unclosed `[check: ...]` block")
            stmt = body_raw
            pred = None
        refs = tuple(TRIAL_REF_PATTERN.findall(m.group("evidence")))
        entries.append(
            LawEntry(
                kind=m.group("kind"),
                law_id=m.group("law_id"),
                statement=stmt,
                predicate=pred,
                evidence_trials=refs,
                line_no=idx,
            )
        )
    return entries, parse_errors


def parse_laws(text: str) -> list[LawEntry]:
    entries, _ = parse_laws_with_errors(text)
    return entries


def verify_laws(
    laws_path: Path,
    ledger_records: list[dict[str, Any]],
    *,
    max_bytes: int = MAX_LAWS_BYTES,
    require_predicates: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    if not laws_path.is_file():
        return {
            "ok": False,
            "errors": [f"Missing laws file: {laws_path}"],
            "confirmed": 0,
            "falsified": 0,
            "predicates_verified": 0,
        }

    raw = laws_path.read_bytes()
    size_bytes = len(raw)
    if size_bytes > max_bytes:
        errors.append(
            f"laws.md exceeds memory ceiling ({size_bytes} > {max_bytes} bytes); "
            f"synthesize and compress redundant findings instead of appending raw logs."
        )

    text = raw.decode("utf-8", errors="replace")
    entries, parse_errors = parse_laws_with_errors(text)
    errors.extend(parse_errors)

    by_trial: dict[str, dict[str, Any]] = {
        str(rec["trial_id"]): rec for rec in ledger_records if "trial_id" in rec
    }
    baseline_rec = by_trial.get("trial-0000") or (ledger_records[0] if ledger_records else {})
    baseline_view = _normalize_trial_view(baseline_rec, baseline_rec)

    rolled_back_trials: set[str] = set()
    for rec in ledger_records:
        if rec.get("verdict") == "HOLDOUT_ROLLBACK":
            for tid in rec.get("invalidated_trials", ()):
                rolled_back_trials.add(str(tid))

    if require_predicates and len(ledger_records) > 1 and not entries:
        errors.append("laws.md contains 0 compiled laws while require_predicates=True and trials > 1")

    seen_ids: set[str] = set()
    confirmed_count = 0
    falsified_count = 0
    predicates_verified = 0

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
            neg_cited = [t for t in entry.evidence_trials if by_trial[t].get("verdict") in NEGATIVE_VERDICTS]
            if neg_cited:
                errors.append(
                    f"Line {entry.line_no} ({entry.law_id}): CONFIRMED law cites rejected trial(s): "
                    f"{', '.join(neg_cited)}"
                )
            has_pos = any(by_trial[t].get("verdict") in POSITIVE_VERDICTS for t in entry.evidence_trials)
            if not has_pos:
                errors.append(
                    f"Line {entry.line_no} ({entry.law_id}): CONFIRMED law must cite at least one accepted trial "
                    f"({sorted(POSITIVE_VERDICTS)})"
                )
            non_audit_pos = [
                t for t in entry.evidence_trials
                if by_trial[t].get("verdict") in POSITIVE_VERDICTS and by_trial[t].get("verdict") != "VERIFIED_ANCHOR"
            ]
            check_targets = non_audit_pos or list(entry.evidence_trials)
        else:
            falsified_count += 1
            neg_eligible = [
                t for t in entry.evidence_trials
                if (by_trial[t].get("verdict") in NEGATIVE_VERDICTS) or (t in rolled_back_trials)
            ]
            if not neg_eligible:
                errors.append(
                    f"Line {entry.line_no} ({entry.law_id}): FALSIFIED boundary must cite at least one rejected "
                    f"or holdout-invalidated trial ({sorted(NEGATIVE_VERDICTS)})"
                )
            pos_unrolled = [
                t for t in entry.evidence_trials
                if (by_trial[t].get("verdict") in POSITIVE_VERDICTS) and (t not in rolled_back_trials)
            ]
            if pos_unrolled:
                errors.append(
                    f"Line {entry.line_no} ({entry.law_id}): FALSIFIED law cites accepted non-invalidated trial(s): "
                    f"{', '.join(pos_unrolled)}"
                )
            check_targets = neg_eligible or list(entry.evidence_trials)

        if require_predicates and not entry.predicate:
            errors.append(
                f"Line {entry.line_no} ({entry.law_id}): missing executable Popperian predicate `[check: <expr>]`"
            )
            continue

        if entry.predicate:
            try:
                all_true = True
                for tid in check_targets:
                    t_view = _normalize_trial_view(by_trial[tid], baseline_rec)
                    if not evaluate_law_predicate(entry.predicate, t_view, baseline_view):
                        all_true = False
                        errors.append(
                            f"Line {entry.line_no} ({entry.law_id}): predicate `[check: {entry.predicate}]` "
                            f"evaluated to False on cited evidence {tid}"
                        )
                cf_results = [
                    evaluate_law_predicate(entry.predicate, cf, baseline_view)
                    for cf in _counterfactual_grid(baseline_view, entry.kind)
                ]
                if all(cf_results):
                    errors.append(
                        f"Line {entry.line_no} ({entry.law_id}): non-falsifiable tautology `[check: {entry.predicate}]` "
                        f"never turns False across physically valid counterfactual boundary grid"
                    )
                elif all_true:
                    predicates_verified += 1
            except (PredicateSyntaxError, ZeroDivisionError, OverflowError, TypeError, ValueError) as exc:
                errors.append(f"Line {entry.line_no} ({entry.law_id}): invalid predicate: {exc}")

    return {
        "ok": len(errors) == 0,
        "bytes": size_bytes,
        "max_bytes": max_bytes,
        "confirmed": confirmed_count,
        "falsified": falsified_count,
        "predicates_verified": predicates_verified,
        "errors": errors,
    }


DEFAULT_LAWS_TEMPLATE = """# Domain Laws & Falsified Boundaries (`laws.md`)

> Compact scientific memory compiled across autonomous experiments (`<= 16 KB`).
> Every law MUST cite verifiable ledger IDs `(evidence: trial-0001)` and should carry
> an executable Popperian predicate `[check: <expr>]` over `trial.*` and `baseline.*`.

## Confirmed Invariants

<!-- Example: - [CONFIRMED] L-01: Multi-order backoff cuts val_bpb below 3.0 [check: trial.dev_loss < 3.0 and trial.invariants_ok] (evidence: trial-0002) -->

## Falsified Boundaries & Dead Ends

<!-- Example: - [FALSIFIED] F-01: Unsmoothed order-5 table bloats AST > 600 [check: trial.ast_nodes > 600 and trial.eff_gain < 0] (evidence: trial-0003) -->
"""
