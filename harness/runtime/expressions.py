"""Small numeric expression trees for portable, data-only computation tools."""
import ast
import operator

import numpy as np

from harness.registry.catalog import substitute


OPS = {
    "add": operator.add, "sub": operator.sub, "mul": operator.mul,
    "div": operator.truediv, "matmul": operator.matmul, "norm": np.linalg.norm,
    "mean": np.mean, "median": np.median, "abs": np.abs, "dot": np.dot,
    "cross": np.cross, "atan2": np.arctan2, "sqrt": np.sqrt,
    "max": np.max, "min": np.min, "sum": np.sum, "std": np.std,
    "percentile": np.percentile, "quantile": np.quantile, "pow": operator.pow,
    "neg": operator.neg, "array": np.asarray, "asarray": np.asarray,
    "gt": np.greater, "ge": np.greater_equal, "lt": np.less, "le": np.less_equal,
    "eq": np.equal, "ne": np.not_equal, "and": np.logical_and, "or": np.logical_or,
    "isfinite": np.isfinite, "hypot": np.hypot,
}


def _binding(value):
    """Compile read-only frame selectors to direct access on the original snapshot."""
    if isinstance(value, dict) and "call_tool" in value:
        key = {"get_rgb": "rgb", "get_depth": "depth"}.get(value["call_tool"])
        args = value.get("args", {})
        frame = args.get("frame") if isinstance(args, dict) else None
        if (not key or set(value) != {"call_tool", "args"} or not isinstance(frame, str)
                or not frame.startswith("$args.") or set(args) != {"frame"}):
            raise ValueError("Only get_rgb/get_depth on a supplied frame can be bound in compute")
        return frame + "." + key
    return value


def translate(code, inputs):
    """Translate numeric compute(s,a) examples into portable trees. Never execute Python."""
    inputs = {k: _binding(v) for k, v in inputs.items()}
    fn, = ast.parse(code).body
    if not isinstance(fn, ast.FunctionDef) or fn.name != "compute":
        raise ValueError("Expected def compute(s, a)")
    scalars, arrays = (arg.arg for arg in fn.args.args)
    variables = {}
    binary = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div",
              ast.Pow: "pow", ast.MatMult: "matmul", ast.BitAnd: "and", ast.BitOr: "or"}
    comparisons = {ast.Eq: "eq", ast.NotEq: "ne", ast.Lt: "lt", ast.LtE: "le",
                   ast.Gt: "gt", ast.GtE: "ge"}

    def convert(node):
        if isinstance(node, ast.Name):
            return variables[node.id]
        if isinstance(node, ast.Dict):
            return {"op": "fields", "items": {ast.literal_eval(k): convert(v)
                    for k, v in zip(node.keys, node.values)}}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return {"op": "neg", "values": [convert(node.operand)]}
        if isinstance(node, ast.BinOp):
            return {"op": binary[type(node.op)], "values": [convert(node.left), convert(node.right)]}
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in comparisons:
            return {"op": comparisons[type(node.ops[0])],
                    "values": [convert(node.left), convert(node.comparators[0])]}
        if isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Name) and node.value.id in (scalars, arrays):
                key = ast.literal_eval(node.slice)
                return inputs.get(key, f"$args.{key}")
            axes = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            indices = [[ast.literal_eval(n) if n is not None else None for n in
                        (a.lower, a.upper, a.step)] if isinstance(a, ast.Slice) else ast.literal_eval(a)
                       for a in axes]
            return {"op": "slice", "value": convert(node.value), "axes": indices}
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func).removeprefix("np.").removeprefix("linalg.")
            arguments = list(node.args)
            if (isinstance(node.func, ast.Attribute) and name not in OPS
                    and node.func.attr in {"sum", "mean", "max", "min", "std"}):
                name = node.func.attr
                arguments.insert(0, node.func.value)
            if name in ("float", "int") and len(node.args) == 1:
                return convert(node.args[0])
            if name not in OPS or any(k.arg not in ("axis", "keepdims") for k in node.keywords):
                raise ValueError(f"Unsupported numeric expression: {name}")
            return {"op": name, "values": [convert(arg) for arg in arguments],
                    "options": {k.arg: ast.literal_eval(k.value) for k in node.keywords}}
        return ast.literal_eval(node)

    for item in fn.body:
        if isinstance(item, ast.Return):
            return convert(item.value)
        if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name):
            variables[item.targets[0].id] = convert(item.value)
        else:
            raise ValueError("Compute tools support numeric assignments and a return expression")
    raise ValueError("Missing return expression")


def compute(tree, args):
    if isinstance(tree, dict):
        if tree["op"] == "fields":
            return {key: compute(value, args) for key, value in tree["items"].items()}
        if tree["op"] == "slice":
            axes = tuple(slice(*i) if isinstance(i, list) else i for i in tree["axes"])
            return compute(tree["value"], args)[axes]
        operation = OPS[tree["op"]]
        return operation(*(compute(child, args) for child in tree["values"]), **tree.get("options", {}))
    return np.asarray(substitute(tree, {"args": args}), dtype=float)


def install(catalog, definition):
    @catalog.register(definition["name"], definition["effect"], version=definition["version"],
                      replace=True, category=definition.get("category", "extensions"), recovery_stage="compute",
                      description=definition.get("description", str(definition["expression"])))
    def evaluate(**args):
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            result = compute(definition["expression"], args)
        outputs = definition.get("outputs")
        if outputs is not None:
            if not isinstance(result, dict) or result.keys() != outputs.keys():
                raise ValueError("Computed fields differ from declared outputs")
            result = {key: _typed(value, outputs[key]) for key, value in result.items()}
        if isinstance(result, dict):
            return {key: x.item() if np.ndim(x) == 0 else x for key, x in result.items()}
        return np.asarray(result).tolist()
    catalog.definitions[definition["name"]] = definition


def _typed(value, kind):
    data = np.asarray(value)
    if data.size and data.dtype.kind in "biuf" and np.all(np.isfinite(data)):
        if kind == "scalar" and data.ndim == 0:
            return data
        if kind == "mask" and data.ndim == 2 and data.dtype.kind == "b":
            return data
        if kind == "image" and data.ndim == 3 and data.shape[-1] == 3:
            if data.min() >= 0 and data.max() <= 255 and np.all(data == np.floor(data)):
                return data.astype(np.uint8)
        if data.ndim == 2 and (kind == "matrix" or (kind == "cloud" and data.shape[1] == 3)
                               or (kind == "depth" and data.min() >= 0 and data.max() > 0)):
            return data
    raise ValueError(f"Invalid {kind} output")
