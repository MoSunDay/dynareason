"""Bounded-depth condition predicate AST validation and pure-functional evaluation."""

import math

CMP_OPS = ("eq", "ne", "lt", "le", "gt", "ge")


def _norm_scalar(value, field):
    if value is None or isinstance(value, bool):
        return value
    if type(value) in (int, float) and math.isfinite(float(value)):
        if type(value) is int:
            return value
        val = float(value)
        return 0.0 if val == 0.0 else val
    if isinstance(value, str):
        return value
    raise ValueError("%s must be a finite JSON scalar" % field)


def _req_str(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("%s must be a non-empty string" % field)
    return value


def validate_predicate_ast(ast, max_depth=8, _depth=0):
    """Validate and canonicalize a bounded-depth condition predicate AST."""
    if ast is None:
        return None
    if _depth > max_depth:
        raise ValueError("predicate AST exceeds max depth %d" % max_depth)
    if not isinstance(ast, dict):
        raise ValueError("predicate AST node must be a dict")
    op = ast.get("op")
    if op == "always":
        val = ast.get("value", True)
        if not isinstance(val, bool):
            raise ValueError("always.value must be bool")
        return {"op": "always", "value": val}
    if op in ("and", "or"):
        args = ast.get("args")
        if not isinstance(args, (list, tuple)) or not args:
            raise ValueError("%s requires non-empty args" % op)
        return {
            "op": op,
            "args": tuple(validate_predicate_ast(a, max_depth, _depth + 1) for a in args),
        }
    if op == "not":
        return {"op": "not", "arg": validate_predicate_ast(ast.get("arg"), max_depth, _depth + 1)}
    if op == "cmp":
        cmp_op = ast.get("cmp")
        if cmp_op not in CMP_OPS:
            raise ValueError("unsupported cmp operator: %s" % cmp_op)
        lhs = _req_str(ast.get("lhs"), "cmp.lhs")
        rhs_raw = ast.get("rhs")
        if isinstance(rhs_raw, dict) and "ref" in rhs_raw:
            rhs = {"ref": _req_str(rhs_raw["ref"], "cmp.rhs.ref")}
        else:
            rhs = _norm_scalar(rhs_raw, "cmp.rhs")
        return {"op": "cmp", "lhs": lhs, "cmp": cmp_op, "rhs": rhs}
    if op in ("has_tag", "has_status"):
        return {
            "op": op,
            "target": _req_str(ast.get("target"), "%s.target" % op),
            "value": _req_str(ast.get("value"), "%s.value" % op),
        }
    raise ValueError("unknown predicate AST op: %s" % op)


def evaluate_predicate_ast(ast, context):
    """Pure functional evaluator for validated condition predicate ASTs."""
    if ast is None:
        return True
    op = ast["op"]
    if op == "always":
        return bool(ast["value"])
    if op == "and":
        return all(evaluate_predicate_ast(arg, context) for arg in ast["args"])
    if op == "or":
        return any(evaluate_predicate_ast(arg, context) for arg in ast["args"])
    if op == "not":
        return not evaluate_predicate_ast(ast["arg"], context)
    if op == "cmp":
        lhs = context.get("vars", {}).get(ast["lhs"])
        rhs = (
            context.get("vars", {}).get(ast["rhs"]["ref"])
            if isinstance(ast["rhs"], dict) else ast["rhs"]
        )
        if lhs is None or rhs is None:
            return False
        cmp_op = ast["cmp"]
        if cmp_op == "eq":
            return lhs == rhs
        if cmp_op == "ne":
            return lhs != rhs
        if cmp_op == "lt":
            return lhs < rhs
        if cmp_op == "le":
            return lhs <= rhs
        if cmp_op == "gt":
            return lhs > rhs
        return lhs >= rhs
    if op == "has_tag":
        return ast["value"] in context.get("tags", {}).get(ast["target"], ())
    if op == "has_status":
        return ast["value"] in context.get("statuses", {}).get(ast["target"], ())
    raise ValueError("unknown predicate op: %s" % op)


def extract_ast_refs(ast):
    """Collect entity/variable/status/tag references mentioned in an AST."""
    if ast is None:
        return ()
    op = ast["op"]
    if op in ("and", "or"):
        refs = []
        for arg in ast["args"]:
            refs.extend(extract_ast_refs(arg))
        return tuple(sorted(set(refs)))
    if op == "not":
        return extract_ast_refs(ast["arg"])
    if op == "cmp":
        refs = [ast["lhs"].split(".")[0]]
        if isinstance(ast["rhs"], dict) and "ref" in ast["rhs"]:
            refs.append(ast["rhs"]["ref"].split(".")[0])
        return tuple(sorted(set(refs)))
    if op in ("has_tag", "has_status"):
        return (ast["target"],)
    return ()
