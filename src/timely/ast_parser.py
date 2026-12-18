"""Pure Python AST Frontend for Timely -> L1 Domain IR (Section 5.1 & 6).

Parses `@timely.func`, `timely.State`, `@timely.flow`, `@timely.schedule`, and
`@timely.hardware` declarations directly from Python AST into L1 Domain IR without
executing model bodies or making scheduling decisions.

Key compiler invariants:
  - SSA renaming for reassigned local variables (e.g., `h = dec(h, ...)` across layers,
    `toks = timely.sample(y)` inside `@timely.flow`).
  - Sequential state-write-to-read threading inside unannotated `@timely.func` bodies
    (so `timely.load(K[l,r,:pos+N])` naturally depends on the preceding `timely.store(K[l,r,pos:pos+N], k)`).
  - Composite call expansion metadata (e.g., `prefill(ids, K_pre, w)` early-publishes
    `K_pre[0..L-1]` in monotonic layer order before `timeof(logits)` and `end(d_prefill)`).
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from timely.formats import (
    AxisFormat,
    ShardingSpec,
    StateSpec,
    bucketed,
    dense,
    paged,
    ragged,
    ring,
    singleton,
    singleton_snap,
)
from timelyrt.ir.l1_domain import (
    AffineExpr,
    ContentionRuleIR,
    L1Flow,
    L1Func,
    L1Hardware,
    L1Module,
    L1Op,
    L1Schedule,
    L1Thread,
    SliceBound,
    StateSlice,
)
from timelyrt.semantics.time_expr import (
    TimeExpr,
    t_const,
    t_end,
    t_max,
    t_origin,
    t_timeof,
)


class TimelyParseError(SyntaxError):
    """Raised when a Timely module specification has invalid frontend syntax."""


def _dotted_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def _strip_timely_prefix(name: Optional[str]) -> Optional[str]:
    if name is None:
        return None
    if name.startswith("timely."):
        return name[len("timely."):]
    return name


def _count_effective_loc(source: str) -> int:
    count = 0
    for line in source.splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            count += 1
    return count


class _SSAContext:
    """Tracks SSA variable renaming and latest state-write handles within one function/thread."""

    def __init__(self, initial_vars: Sequence[str] = ()) -> None:
        self.version: Dict[str, int] = {}
        self.current_name: Dict[str, str] = {v: v for v in initial_vars}
        self.last_state_write: Dict[str, str] = {}  # state_name -> op handle
        self.last_op_handle: Optional[str] = None
        self.handle_aliases: Dict[str, str] = {}  # e.g. "c[0]" -> "c[0]"

    def read(self, name: str) -> str:
        return self.current_name.get(name, name)

    def bind(self, name: str) -> str:
        # Subscripted targets like `c[0]` keep their exact indexed name
        if "[" in name:
            self.current_name[name] = name
            return name
        if name not in self.version:
            self.version[name] = 0
            # Keep first binding clean if not already a parameter; else version it
            if name in self.current_name:
                self.version[name] = 1
                ssa = f"{name}_v1"
                self.current_name[name] = ssa
                return ssa
            self.current_name[name] = name
            return name
        self.version[name] += 1
        ssa = f"{name}_v{self.version[name]}"
        self.current_name[name] = ssa
        return ssa


class TimelyASTParser:
    """Parses one or more Timely Python source files into a single L1Module."""

    def __init__(self, module_name: str = "timely_module") -> None:
        self.module = L1Module(name=module_name)
        self._tmp_counter = 0

    def _fresh(self, prefix: str = "_v") -> str:
        self._tmp_counter += 1
        return f"{prefix}{self._tmp_counter}"

    def parse_source(self, source: str, label: str = "<string>") -> L1Module:
        tree = ast.parse(source, filename=label)
        self.module.source_loc[label] = _count_effective_loc(source)
        for node in tree.body:
            if isinstance(node, ast.Assign):
                self._parse_top_assign(node)
            elif isinstance(node, ast.FunctionDef):
                self._parse_decorated_func(node)
        return self.module

    # --- Top-level constants & State declarations ---

    def _eval_const(self, node: ast.AST, env: Optional[Dict[str, Any]] = None) -> Any:
        local = env or {}
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in local:
                return local[node.id]
            if node.id in self.module.constants:
                return self.module.constants[node.id]
            return node.id
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            v = self._eval_const(node.operand, env)
            if isinstance(v, (int, float)):
                return -v
        if isinstance(node, ast.BinOp):
            l = self._eval_const(node.left, env)
            r = self._eval_const(node.right, env)
            if isinstance(l, (int, float)) and isinstance(r, (int, float)):
                if isinstance(node.op, ast.Add):
                    return l + r
                if isinstance(node.op, ast.Sub):
                    return l - r
                if isinstance(node.op, ast.Mult):
                    return l * r
                if isinstance(node.op, ast.FloorDiv):
                    return l // r
                if isinstance(node.op, ast.Div):
                    return l / r
                if isinstance(node.op, ast.Pow):
                    return l ** r
        if isinstance(node, (ast.Tuple, ast.List)):
            return tuple(self._eval_const(e, env) for e in node.elts)
        if isinstance(node, ast.Dict):
            return {
                self._eval_const(k, env): self._eval_const(v, env)
                for k, v in zip(node.keys, node.values)
                if k is not None
            }
        return ast.unparse(node)

    def _parse_axis_format(self, node: ast.AST) -> AxisFormat:
        if isinstance(node, ast.Name):
            n = node.id
            if n == "dense":
                return dense
            if n == "singleton":
                return singleton
            if n == "ragged":
                return ragged
        if isinstance(node, ast.Attribute):
            n = _strip_timely_prefix(_dotted_name(node))
            if n == "dense":
                return dense
            if n == "singleton":
                return singleton
            if n == "ragged":
                return ragged
        if isinstance(node, ast.Call):
            fn = _strip_timely_prefix(_dotted_name(node.func))
            args = [self._eval_const(a) for a in node.args]
            kw = {k.arg: self._eval_const(k.value) for k in node.keywords if k.arg}
            if fn == "paged":
                return paged(*args, **kw)
            if fn == "ring":
                return ring(*args, **kw)
            if fn == "bucketed":
                return bucketed(*args, **kw)
            if fn == "singleton_snap":
                return singleton_snap(*args, **kw)
        raise TimelyParseError(f"Unknown axis format: {ast.unparse(node)}")

    def _parse_sharding(self, node: ast.AST) -> Optional[ShardingSpec]:
        if isinstance(node, ast.Constant) and node.value is None:
            return None
        if isinstance(node, ast.Call):
            fn = _strip_timely_prefix(_dotted_name(node.func))
            if fn == "Shard":
                axes = tuple(self._eval_const(a) for a in node.args)
                return ShardingSpec(axes=axes)
        return None

    def _parse_top_assign(self, node: ast.Assign) -> None:
        val = node.value
        # Single-target `State(...)` declaration
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and isinstance(val, ast.Call):
            fn = _strip_timely_prefix(_dotted_name(val.func))
            if fn == "State":
                target_name = node.targets[0].id
                shape_raw = self._eval_const(val.args[0])
                shape = tuple(shape_raw) if isinstance(shape_raw, (tuple, list)) else (shape_raw,)
                fmt_node = val.args[1]
                if not isinstance(fmt_node, (ast.Tuple, ast.List)):
                    raise TimelyParseError("timely.State formats must be a tuple/list")
                fmts = tuple(self._parse_axis_format(e) for e in fmt_node.elts)
                kw: Dict[str, Any] = {}
                sharding: Optional[ShardingSpec] = None
                for k in val.keywords:
                    if k.arg == "sharding":
                        sharding = self._parse_sharding(k.value)
                    elif k.arg:
                        kw[k.arg] = self._eval_const(k.value)
                spec = StateSpec(
                    shape=shape,
                    formats=fmts,
                    dtype=kw.get("dtype", "bf16"),
                    name=kw.get("name", target_name) or target_name,
                    sharding=sharding,
                    layer_subset=kw.get("layer_subset"),
                )
                self.module.states[target_name] = spec
                return

        const_val = self._eval_const(val)
        for tgt in node.targets:
            if isinstance(tgt, ast.Name):
                self.module.constants[tgt.id] = const_val
            elif isinstance(tgt, (ast.Tuple, ast.List)):
                if not isinstance(const_val, (tuple, list)):
                    raise TimelyParseError(
                        f"Top-level unpack assignment '{ast.unparse(node)}' requires a tuple/list RHS, got {type(const_val).__name__}"
                    )
                if len(const_val) != len(tgt.elts):
                    raise TimelyParseError(
                        f"Top-level unpack assignment '{ast.unparse(node)}' length mismatch: "
                        f"{len(tgt.elts)} targets vs {len(const_val)} values"
                    )
                for elt, v in zip(tgt.elts, const_val):
                    if not isinstance(elt, ast.Name):
                        raise TimelyParseError(
                            f"Unsupported nested/non-name unpack target '{ast.unparse(elt)}' in '{ast.unparse(node)}'"
                        )
                    self.module.constants[elt.id] = v
            else:
                raise TimelyParseError(
                    f"Unsupported top-level assignment target '{ast.unparse(tgt)}' in '{ast.unparse(node)}'"
                )

    # --- Decorated function dispatch ---

    def _parse_decorated_func(self, node: ast.FunctionDef) -> None:
        for dec in node.decorator_list:
            dec_name: Optional[str] = None
            dec_kw: Dict[str, Any] = {}
            if isinstance(dec, ast.Call):
                dec_name = _strip_timely_prefix(_dotted_name(dec.func))
                dec_kw = {k.arg: self._eval_const(k.value) for k in dec.keywords if k.arg}
            else:
                dec_name = _strip_timely_prefix(_dotted_name(dec))

            if dec_name == "func":
                self.module.funcs[node.name] = self._parse_func(node, dec_kw)
                return
            if dec_name == "flow":
                self.module.flows[node.name] = self._parse_flow(node, dec_kw)
                return
            if dec_name == "schedule":
                self.module.schedules[node.name] = self._parse_schedule(node, dec_kw)
                return
            if dec_name == "hardware":
                self.module.hardware = self._parse_hardware(node, dec_kw)
                return

    # --- Affine & Slice Expressions ---

    def _parse_affine(self, node: ast.AST, env: Optional[Dict[str, Any]] = None) -> AffineExpr:
        local = env or {}
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return AffineExpr.constant(node.value)
        if isinstance(node, ast.Name):
            if node.id in local and isinstance(local[node.id], int):
                return AffineExpr.constant(local[node.id])
            c = self.module.constants.get(node.id)
            if isinstance(c, int):
                return AffineExpr.constant(c)
            return AffineExpr.var(node.id, 1)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return self._parse_affine(node.operand, env) * (-1)
        if isinstance(node, ast.BinOp):
            l = self._parse_affine(node.left, env)
            r = self._parse_affine(node.right, env)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                if l.is_const():
                    return r * l.const
                if r.is_const():
                    return l * r.const
        raise TimelyParseError(f"Non-affine slice index expression: {ast.unparse(node)}")

    def _parse_state_slice(self, node: ast.Subscript, env: Optional[Dict[str, Any]] = None) -> StateSlice:
        state_name = _dotted_name(node.value) or ast.unparse(node.value)
        idx = node.slice
        elts = idx.elts if isinstance(idx, ast.Tuple) else [idx]
        bounds: List[SliceBound] = []
        for e in elts:
            if isinstance(e, ast.Slice):
                lo = self._parse_affine(e.lower, env) if e.lower is not None else AffineExpr.constant(0)
                if e.upper is None:
                    raise TimelyParseError(f"Open upper slice bound unsupported in {ast.unparse(node)}")
                hi = self._parse_affine(e.upper, env)
                bounds.append(SliceBound(lo=lo, hi=hi))
            else:
                pt = self._parse_affine(e, env)
                bounds.append(SliceBound.point(pt))
        return StateSlice(state_name=state_name, axes=tuple(bounds))

    # --- Logical Time Expressions ---

    def _render_var_ref(self, node: ast.AST, env: Dict[str, Any], ssa: _SSAContext) -> str:
        if isinstance(node, ast.Name):
            return ssa.read(node.id)
        if isinstance(node, ast.Subscript):
            base = _dotted_name(node.value) or ast.unparse(node.value)
            idx = self._eval_const(node.slice, env)
            return f"{base}[{idx}]"
        return ast.unparse(node)

    def _parse_time_expr(self, node: ast.AST, env: Dict[str, Any], ssa: _SSAContext) -> TimeExpr:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return t_const(node.value)
        if isinstance(node, ast.Name):
            if node.id in env:
                v = env[node.id]
                if isinstance(v, TimeExpr):
                    return v
                if isinstance(v, int):
                    return t_const(v)
            if node.id == "T":
                return t_origin("T")
            c = self.module.constants.get(node.id)
            if isinstance(c, int):
                return t_const(c)
            return t_origin(node.id)
        if isinstance(node, ast.Attribute):
            dn = _strip_timely_prefix(_dotted_name(node))
            if dn == "T":
                return t_origin("T")
        if isinstance(node, ast.Subscript):
            base = _dotted_name(node.value)
            if base and base in env and isinstance(env[base], dict):
                idx = self._eval_const(node.slice, env)
                if idx in env[base]:
                    return env[base][idx]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            l = self._parse_time_expr(node.left, env, ssa)
            r_val = self._eval_const(node.right, env)
            if isinstance(r_val, int):
                return (l + r_val).simplify()
            l_val = self._eval_const(node.left, env)
            r = self._parse_time_expr(node.right, env, ssa)
            if isinstance(l_val, int):
                return (r + l_val).simplify()
        if isinstance(node, ast.Call):
            fn = _strip_timely_prefix(_dotted_name(node.func))
            if fn == "timeof" and len(node.args) == 1:
                arg = self._render_var_ref(node.args[0], env, ssa)
                return t_timeof(arg)
            if fn == "end" and len(node.args) == 1:
                arg = self._render_var_ref(node.args[0], env, ssa)
                return t_end(ssa.handle_aliases.get(arg, arg))
            if fn == "max":
                return t_max(*(self._parse_time_expr(a, env, ssa) for a in node.args))
        raise TimelyParseError(f"Unsupported logical time expression: {ast.unparse(node)}")

    # --- Statement & Expression Lowering to L1Op ---

    def _lower_expr(
        self,
        node: ast.AST,
        ops: List[L1Op],
        env: Dict[str, Any],
        ssa: _SSAContext,
        raw_targets: Optional[Tuple[str, ...]] = None,
        is_sequential_func: bool = False,
    ) -> Tuple[str, ...]:
        if isinstance(node, ast.Name):
            return (ssa.read(node.id),)
        if isinstance(node, ast.Constant):
            return (repr(node.value),)
        if isinstance(node, ast.Attribute):
            return (ast.unparse(node),)
        if isinstance(node, ast.Subscript):
            return (self._render_var_ref(node, env, ssa),)

        # Unwrap `.at(t)`
        time_expr: Optional[TimeExpr] = None
        call_node = node
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "at"
            and len(node.args) == 1
        ):
            time_expr = self._parse_time_expr(node.args[0], env, ssa)
            call_node = node.func.value

        if isinstance(call_node, ast.Call):
            op_name = _strip_timely_prefix(_dotted_name(call_node.func)) or ast.unparse(call_node.func)
            inputs: List[str] = []
            state_reads: List[StateSlice] = []
            state_writes: List[StateSlice] = []
            state_frees: List[StateSlice] = []
            attrs: Dict[str, Any] = {}
            early_publishes: List[str] = []
            implicit_time_deps: List[TimeExpr] = []

            for k in call_node.keywords:
                if k.arg:
                    attrs[k.arg] = self._eval_const(k.value, env)

            if op_name == "load" and len(call_node.args) >= 1 and isinstance(call_node.args[0], ast.Subscript):
                sl = self._parse_state_slice(call_node.args[0], env)
                state_reads.append(sl)
                inputs.append(self._render_var_ref(call_node.args[0], env, ssa))
                if time_expr is None and sl.state_name in ssa.last_state_write:
                    implicit_time_deps.append(t_end(ssa.last_state_write[sl.state_name]))
            elif op_name == "store" and len(call_node.args) >= 2 and isinstance(call_node.args[0], ast.Subscript):
                sl = self._parse_state_slice(call_node.args[0], env)
                state_writes.append(sl)
                val_vars = self._lower_expr(call_node.args[1], ops, env, ssa, is_sequential_func=is_sequential_func)
                inputs.extend(val_vars)
            elif op_name == "free" and len(call_node.args) >= 1 and isinstance(call_node.args[0], ast.Subscript):
                sl = self._parse_state_slice(call_node.args[0], env)
                state_frees.append(sl)
                inputs.append(self._render_var_ref(call_node.args[0], env, ssa))
            elif op_name == "copy" and len(call_node.args) >= 2:
                dst_arg, src_arg = call_node.args[0], call_node.args[1]
                if isinstance(dst_arg, ast.Subscript):
                    state_writes.append(self._parse_state_slice(dst_arg, env))
                if isinstance(src_arg, ast.Subscript):
                    state_reads.append(self._parse_state_slice(src_arg, env))
                inputs.append(self._render_var_ref(src_arg, env, ssa))
                attrs["dst"] = self._render_var_ref(dst_arg, env, ssa)
            else:
                for arg in call_node.args:
                    if isinstance(arg, ast.Subscript):
                        base = _dotted_name(arg.value)
                        if base and (base in self.module.states or base.startswith(("K", "V", "S", "X"))):
                            try:
                                state_reads.append(self._parse_state_slice(arg, env))
                            except TimelyParseError:
                                pass
                        inputs.append(self._render_var_ref(arg, env, ssa))
                    else:
                        sub_vars = self._lower_expr(arg, ops, env, ssa, is_sequential_func=is_sequential_func)
                        inputs.extend(sub_vars)

            # In sequential `@timely.func`, unannotated statements chain monotonically in program order
            if time_expr is None and is_sequential_func and ssa.last_op_handle is not None:
                implicit_time_deps.append(t_end(ssa.last_op_handle))

            if time_expr is None and implicit_time_deps:
                in_deps = [t_timeof(x) for x in inputs if not x.startswith(("'", '"')) and "[" not in x]
                time_expr = t_max(*(in_deps + implicit_time_deps))

            # Bind outputs with SSA renaming AFTER reading all inputs!
            if raw_targets is not None:
                outs = tuple(ssa.bind(n) for n in raw_targets)
            else:
                outs = (self._fresh(f"{op_name}_"),)

            # Determine handle name: for `c[l] = timely.copy(...)` preserve `c[l]` handle
            if raw_targets is not None and len(raw_targets) == 1 and "[" in raw_targets[0]:
                handle = raw_targets[0]
                ssa.handle_aliases[raw_targets[0]] = handle
            else:
                handle = self._fresh(f"d_{op_name}_")
                if raw_targets is not None and len(raw_targets) == 1:
                    ssa.handle_aliases[raw_targets[0]] = handle

            # Composite prefill early-publishes per-layer K_pre[0..L-1] slices
            is_composite = op_name in ("prefill", "submit", "layer", "model")
            if op_name == "prefill" and len(call_node.args) >= 2:
                k_arg_name = _dotted_name(call_node.args[1])
                num_l = self.module.constants.get("L")
                if k_arg_name and isinstance(num_l, int):
                    early_publishes.extend(f"{k_arg_name}[{li}]" for li in range(num_l))

            op = L1Op(
                op_name=op_name,
                outputs=outs,
                handle=handle,
                inputs=tuple(inputs),
                time_expr=time_expr,
                state_reads=tuple(state_reads),
                state_writes=tuple(state_writes),
                state_frees=tuple(state_frees),
                attrs=attrs,
                source_line=getattr(node, "lineno", 0),
                is_composite=is_composite,
                early_publishes=tuple(early_publishes),
            )
            ops.append(op)
            ssa.last_op_handle = handle
            for wsl in state_writes:
                ssa.last_state_write[wsl.state_name] = handle
            return outs

        if isinstance(node, ast.BinOp):
            l = self._lower_expr(node.left, ops, env, ssa, is_sequential_func=is_sequential_func)
            r = self._lower_expr(node.right, ops, env, ssa, is_sequential_func=is_sequential_func)
            op_map = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}
            op_name = op_map.get(type(node.op), "binop")
            outs = tuple(ssa.bind(n) for n in raw_targets) if raw_targets is not None else (self._fresh(f"{op_name}_"),)
            h = self._fresh(f"d_{op_name}_")
            ops.append(
                L1Op(
                    op_name=op_name,
                    outputs=outs,
                    handle=h,
                    inputs=(l[0], r[0]),
                    source_line=getattr(node, "lineno", 0),
                )
            )
            ssa.last_op_handle = h
            return outs

        raise TimelyParseError(f"Unsupported expression in Timely body: {ast.unparse(node)}")

    def _lower_stmts(
        self,
        stmts: Sequence[ast.stmt],
        ops: List[L1Op],
        env: Dict[str, Any],
        ssa: _SSAContext,
        is_sequential_func: bool = False,
    ) -> Tuple[str, ...]:
        ret_vars: Tuple[str, ...] = ()
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                t = stmt.targets[0]
                if isinstance(t, ast.Name):
                    raw_targets: Tuple[str, ...] = (t.id,)
                elif isinstance(t, ast.Tuple):
                    raw_targets = tuple(
                        e.id if isinstance(e, ast.Name) else ast.unparse(e) for e in t.elts
                    )
                elif isinstance(t, ast.Subscript):
                    raw_targets = (self._render_var_ref(t, env, ssa),)
                else:
                    raw_targets = (self._fresh("out_"),)
                self._lower_expr(
                    stmt.value, ops, env, ssa, raw_targets=raw_targets, is_sequential_func=is_sequential_func
                )
            elif isinstance(stmt, ast.Expr):
                if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                    continue
                self._lower_expr(
                    stmt.value, ops, env, ssa, raw_targets=(), is_sequential_func=is_sequential_func
                )
            elif isinstance(stmt, ast.Return) and stmt.value is not None:
                ret_vars = self._lower_expr(
                    stmt.value, ops, env, ssa, is_sequential_func=is_sequential_func
                )
            elif isinstance(stmt, ast.For):
                loop_var = stmt.target.id if isinstance(stmt.target, ast.Name) else "_i"
                iter_node = stmt.iter
                trip_count: Optional[int] = None
                if isinstance(iter_node, ast.Call) and _dotted_name(iter_node.func) == "range":
                    val = self._eval_const(iter_node.args[0], env)
                    if isinstance(val, int):
                        trip_count = val
                if trip_count is not None and trip_count <= 256:
                    for i in range(trip_count):
                        sub_env = {**env, loop_var: i}
                        self._lower_stmts(stmt.body, ops, sub_env, ssa, is_sequential_func=is_sequential_func)
                else:
                    # Symbolic step loop (e.g., `for t in range(req.max_tok):`)
                    # Step `t` starts after any prompt initialization in outer scope
                    step_origin = t_max(t_origin(loop_var), t_end(ssa.last_op_handle)) if ssa.last_op_handle else t_origin(loop_var)
                    sub_env = {**env, loop_var: step_origin}
                    self._lower_stmts(stmt.body, ops, sub_env, ssa, is_sequential_func=is_sequential_func)
        return ret_vars

    # --- Parse @timely.func / @timely.flow / @timely.schedule / @timely.hardware ---

    def _get_param_names(self, fn: ast.FunctionDef) -> Tuple[str, ...]:
        names = [a.arg for a in fn.args.args]
        names.extend(a.arg for a in fn.args.kwonlyargs)
        return tuple(names)

    def _parse_func(self, node: ast.FunctionDef, dec_kw: Dict[str, Any]) -> L1Func:
        params = self._get_param_names(node)
        ssa = _SSAContext(initial_vars=params)
        ops: List[L1Op] = []
        ret_vars = self._lower_stmts(node.body, ops, {}, ssa, is_sequential_func=True)
        return L1Func(
            name=node.name,
            params=params,
            ops=ops,
            return_vars=ret_vars,
            attrs=dec_kw,
        )

    def _parse_flow(self, node: ast.FunctionDef, dec_kw: Dict[str, Any]) -> L1Flow:
        params = self._get_param_names(node)
        ssa = _SSAContext(initial_vars=params)
        ops: List[L1Op] = []
        self._lower_stmts(node.body, ops, {}, ssa, is_sequential_func=False)
        return L1Flow(
            name=node.name,
            params=params,
            chunk_align=str(dec_kw.get("chunk_align", "tile_m")),
            eviction=str(dec_kw.get("eviction", "lifo")),
            lead=int(dec_kw.get("lead", 1)),
            max_concurrency=int(dec_kw.get("max_concurrency", 64)),
            prefix_caching=bool(dec_kw.get("prefix_caching", True)),
            ops=ops,
            attrs=dec_kw,
        )

    def _parse_schedule(self, node: ast.FunctionDef, dec_kw: Dict[str, Any]) -> L1Schedule:
        params = self._get_param_names(node)
        env: Dict[str, Any] = dict(self.module.constants)
        defaults = node.args.kw_defaults
        for arg, dval in zip(node.args.kwonlyargs, defaults):
            if dval is not None:
                env[arg.arg] = self._eval_const(dval, env)
        env.update(dec_kw)

        threads: List[L1Thread] = []
        main_ops: List[L1Op] = []
        main_ssa = _SSAContext(initial_vars=params)
        domains: Dict[str, Dict[int, TimeExpr]] = {}
        nb_found = int(env.get("NB", 1))
        ii_found = int(env.get("II", 1))

        for stmt in node.body:
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Call)
                and _strip_timely_prefix(_dotted_name(stmt.value.func)) == "domain"
            ):
                d_name = stmt.targets[0].id
                nb_val = int(self._eval_const(stmt.value.args[0], env))
                nb_found = nb_val
                at_lambda = None
                for k in stmt.value.keywords:
                    if k.arg == "at" and isinstance(k.value, ast.Lambda):
                        at_lambda = k.value
                mapping: Dict[int, TimeExpr] = {}
                for b in range(nb_val):
                    if at_lambda is not None:
                        p_name = at_lambda.args.args[0].arg
                        sub_env = {**env, p_name: b}
                        mapping[b] = self._parse_time_expr(at_lambda.body, sub_env, main_ssa)
                    else:
                        mapping[b] = (t_origin("T") + b * ii_found).simplify()
                domains[d_name] = mapping
                env[d_name] = mapping
                continue

            if (
                isinstance(stmt, ast.For)
                and isinstance(stmt.iter, ast.Name)
                and stmt.iter.id in domains
            ):
                d_name = stmt.iter.id
                loop_var = stmt.target.id if isinstance(stmt.target, ast.Name) else "b"
                for b_idx in sorted(domains[d_name].keys()):
                    t_ops: List[L1Op] = []
                    t_ssa = _SSAContext(initial_vars=params)
                    sub_env = {**env, loop_var: b_idx}
                    self._lower_stmts(stmt.body, t_ops, sub_env, t_ssa, is_sequential_func=False)
                    threads.append(L1Thread(name=f"{node.name}_mb{b_idx}", ops=t_ops))
                continue

            self._lower_stmts([stmt], main_ops, env, main_ssa, is_sequential_func=False)

        if main_ops:
            threads.insert(0, L1Thread(name=f"{node.name}_main", ops=main_ops))

        return L1Schedule(
            name=node.name,
            params=params,
            threads=threads,
            nb=nb_found,
            ii=ii_found,
            granularity=int(env.get("G", 1)),
            attrs=dec_kw,
        )

    def _parse_hardware(self, node: ast.FunctionDef, dec_kw: Dict[str, Any]) -> L1Hardware:
        hw = L1Hardware(name=node.name, attrs=dict(dec_kw))
        pool_vars: Dict[str, str] = {}
        local_env: Dict[str, Any] = {}

        for stmt in node.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                tname = stmt.targets[0].id
                val = stmt.value
                if isinstance(val, ast.Call):
                    fn = _strip_timely_prefix(_dotted_name(val.func))
                    if fn == "ResourcePool":
                        pname = str(self._eval_const(val.args[0], local_env))
                        kw = {k.arg: self._eval_const(k.value, local_env) for k in val.keywords if k.arg}
                        pool_vars[tname] = pname
                        hw.resource_pools[pname] = kw
                        continue
                    if fn == "DeviceMesh":
                        hw.num_devices = int(self._eval_const(val.args[0], local_env))
                        kw = {k.arg: self._eval_const(k.value, local_env) for k in val.keywords if k.arg}
                        if "topology" in kw:
                            hw.link_topology = str(kw["topology"])
                        if "link_bw_gbps" in kw:
                            hw.link_bw_gbps = float(kw["link_bw_gbps"])
                        if "link_latency_us" in kw:
                            hw.link_latency_us = float(kw["link_latency_us"])
                        continue
                cval = self._eval_const(val, local_env)
                local_env[tname] = cval
                if hasattr(hw, tname):
                    setattr(hw, tname, cval)
                elif tname == "hbm_gb" and isinstance(cval, (int, float)):
                    hw.hbm_bytes = int(cval * 1024**3)
                else:
                    hw.attrs[tname] = cval
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                fn = _strip_timely_prefix(_dotted_name(stmt.value.func))
                if fn == "ContentionRule" and len(stmt.value.args) == 3:
                    p_arg = stmt.value.args[0]
                    p_name = (
                        pool_vars.get(p_arg.id, p_arg.id)
                        if isinstance(p_arg, ast.Name)
                        else str(self._eval_const(p_arg, local_env))
                    )
                    streams = tuple(str(s) for s in self._eval_const(stmt.value.args[1], local_env))
                    policy = str(self._eval_const(stmt.value.args[2], local_env))
                    if len(streams) == 2:
                        hw.contention_rules.append(
                            ContentionRuleIR(pool_name=p_name, streams=(streams[0], streams[1]), policy=policy)
                        )
        return hw


def parse_source(source: str, module_name: str = "timely_module", label: str = "<string>") -> L1Module:
    return TimelyASTParser(module_name=module_name).parse_source(source, label=label)


def parse_file(path: Union[str, Path], module_name: Optional[str] = None) -> L1Module:
    p = Path(path)
    return parse_source(p.read_text(encoding="utf-8"), module_name=module_name or p.stem, label=str(p))


def parse_files(paths: Sequence[Union[str, Path]], module_name: str = "timely_module") -> L1Module:
    parser = TimelyASTParser(module_name=module_name)
    for p in paths:
        fp = Path(p)
        parser.parse_source(fp.read_text(encoding="utf-8"), label=str(fp))
    return parser.module
