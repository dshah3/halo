"""CUDA graphs over reentrant activation-checkpointed layer calls. Each call signature (layer, argument shapes, autocast)
gets two graphs: the first pass's no-grad forward, and the recompute with its backward. A launch-bound step then pays a
few launches per layer call instead of hundreds. Integer inputs (positions, masks, distances) are layout: a graph
replays only while they equal the ones it was captured with. Single-process runs only; ``HALO_CHECKPOINT_GRAPHS=0``
turns it off.

A signature's forward graph may also keep the outputs of frozen ops (``keep_or_replay``: the expert GEMMs of a frozen
MoE) for its recompute, which then skips them. The graph copies them to buffers outside the shared pool, where another
graph's replay would overwrite them; a call's kept outputs move to a copy only when its own signature replays again
before its backward, and are copied back before that backward.

Where memory allows, a call is not checkpointed at all (``HALO_CHECKPOINT_SKIP_RECOMPUTE``): once every signature is
graphed, a plan ranks them by forward milliseconds per byte of saved activations and gives each of the best a set of
graphs per call in a forward, whose grad-enabled forward keeps its activations for a backward graph with no recompute."""

from __future__ import annotations

import contextlib
import functools
import logging
import weakref
from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils._pytree import tree_flatten, tree_unflatten

from halo.env import env_flag

logger = logging.getLogger(__name__)

_ENABLED = env_flag("HALO_CHECKPOINT_GRAPHS", True)
# Eager calls of a signature before its capture: the first compiles and autotunes the call's kernels.
_EAGER_CALLS_BEFORE_CAPTURE = 2
# Share of device memory the eager peak reservation and every graph's buffers and pool may fill together; the rest
# absorbs a capture's pool growth, which is known only after it.
_MEMORY_FILL = 0.8
# Multiples of a call's input bytes a forward capture holds for the backward capture that follows it.
_BACKWARD_RESERVE = 2
# The same share for kept frozen outputs, lower so they never take memory a later call signature's graphs need.
_KEEP_MEMORY_FILL = 0.7
_KEEP_ENABLED = env_flag("HALO_CHECKPOINT_KEEP_FROZEN", True)
_SKIP_RECOMPUTE_ENABLED = env_flag("HALO_CHECKPOINT_SKIP_RECOMPUTE", True)
# Device memory the calls run without recompute leave free above the highest step peak seen, for allocator slack and
# shapes no step has shown yet.
_SKIP_MEMORY_MARGIN = 8 * 2**30
# Set on a live layout tensor once it is checked equal to a graph's: the ids of the captured tensors it matches.
_LAYOUT_MATCH_ATTR = "_halo_graph_layout_match"
_SCALAR_TYPES = (type(None), bool, int, float, str, torch.dtype, torch.device)

_pool: tuple | None = None
# One capture stream for every graph: the allocator reuses a freed pool block only on the stream that allocated it.
_stream: torch.cuda.Stream | None = None
_budget = {"peak": None, "held": 0, "exhausted": False}
# The plan of calls run without recompute, made once: the bytes it may still take, None before it is made.
_skip_plan = {"room": None}
# The highest reservation any step has reached. Trainers reset torch's peak counters every step, so the plan reads this,
# sampled in every graphed call and backward, instead of one step's peak so far.
_step_peak = [0]


class _Ineligible(Exception):
    """A call no graph may replay; it runs the eager checkpoint for good."""


def _tensor_key(tensor: torch.Tensor) -> tuple:
    return (tuple(tensor.shape), tensor.stride(), tensor.dtype, tensor.device, tensor.requires_grad)


def _leaf_key(leaf) -> tuple:
    if isinstance(leaf, torch.Tensor):
        return ("tensor", *_tensor_key(leaf))
    if isinstance(leaf, _SCALAR_TYPES):
        return ("value", leaf)
    raise _Ineligible(f"argument of type {type(leaf).__name__}")


def _is_layout(tensor: torch.Tensor) -> bool:
    return not (tensor.is_floating_point() or tensor.is_complex())


def _static_like(tensor: torch.Tensor) -> torch.Tensor:
    return torch.empty_strided(tensor.shape, tensor.stride(), dtype=tensor.dtype, device=tensor.device)


def _layout_matches(live: torch.Tensor, captured: torch.Tensor) -> bool:
    """One host read per live tensor: a forward builds its positions and masks once and hands them to every layer."""
    if live is captured:
        return True
    matched = getattr(live, _LAYOUT_MATCH_ATTR, None)
    if matched is None:
        matched = set()
        setattr(live, _LAYOUT_MATCH_ATTR, matched)
    if id(captured) not in matched:
        if _tensor_key(live) != _tensor_key(captured) or not torch.equal(live, captured):
            return False
        matched.add(id(captured))
    return True


def _reachable_leaves(roots) -> set[int]:
    """Ids of the leaf tensors a backward from ``roots`` accumulates into."""
    seen, leaves, stack = set(), set(), [root.grad_fn for root in roots if root.grad_fn is not None]
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        variable = getattr(node, "variable", None)
        if variable is not None:
            leaves.add(id(variable))
        stack.extend(next_node for next_node, _ in node.next_functions)
    return leaves


def _has_hooks(layer: nn.Module, params: list[torch.Tensor]) -> bool:
    module_hooks = any(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
        for module in layer.modules()
    )
    param_hooks = any(param._backward_hooks or getattr(param, "_post_accumulate_grad_hooks", None) for param in params)
    global_hooks = nn.modules.module._global_forward_hooks or nn.modules.module._global_forward_pre_hooks
    return bool(module_hooks or param_hooks or global_hooks)


def _within_budget(extra: int, fill: float = _MEMORY_FILL) -> bool:
    """Graphs hold their buffers and pool for the run, so they take only memory the eager peak leaves."""
    if _budget["exhausted"]:
        return False
    if _budget["peak"] is None:
        _budget["peak"] = torch.cuda.max_memory_reserved()
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    if fill < _MEMORY_FILL:
        return _budget["peak"] + _budget["held"] + extra <= fill * total
    if _budget["peak"] + _budget["held"] + extra > _MEMORY_FILL * total:
        _budget["exhausted"] = True
        logger.info(
            f"Checkpoint graphs: memory budget reached ({_budget['held'] / 2**30:.1f} GiB held over a "
            f"{_budget['peak'] / 2**30:.1f} GiB eager reservation); later call signatures stay eager."
        )
        return False
    return True


def _capture(
    body: Callable[[], object],
    after_warmup: Callable[[], None] | None = None,
    pool: tuple | None = None,
    warm: bool = True,
) -> tuple[torch.cuda.CUDAGraph, object]:
    """``body`` once eagerly on a side stream unless ``warm`` is off, then (after ``after_warmup()``) captured into
    ``pool``, by default the shared one; returns the graph and the captured run's outputs, the static tensors each
    replay rewrites."""
    global _pool, _stream
    if _pool is None:
        _pool, _stream = torch.cuda.graph_pool_handle(), torch.cuda.Stream()
    stream = _stream
    if warm:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            body()
        torch.cuda.current_stream().wait_stream(stream)
    if after_warmup is not None:
        after_warmup()
    # Measured past the warm-up, whose cached blocks the eager allocator reuses, so only the graph's pool counts.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    reserved = torch.cuda.memory_reserved()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool or _pool, stream=stream, capture_error_mode="thread_local"):
        outputs = body()
    _budget["held"] += max(torch.cuda.memory_reserved() - reserved, 0)
    return graph, outputs


def _hand_out_grads(params: list[torch.Tensor], wanted: list[int], grads: tuple, arity: int) -> tuple:
    """A backward graph's static ``grads`` (the wanted inputs', then the parameters'): parameter gradients accumulated
    as autograd would, input gradients copied out for the caller."""
    missing, accumulated, increments = [], [], []
    for param, grad in zip(params, grads[len(wanted) :], strict=True):
        if grad is None:
            continue
        if param.grad is None:
            missing.append((param, grad))
        else:
            accumulated.append(param.grad)
            increments.append(grad)
    for param, grad in missing:
        param.grad = grad.clone()
    if accumulated:
        torch._foreach_add_(accumulated, increments)
    result = [None] * arity
    for index, grad in zip(wanted, grads[: len(wanted)], strict=True):
        result[index] = None if grad is None else grad.clone()
    return tuple(result)


class _Kept:
    """One call's kept frozen outputs: in its signature's forward pool (``copies`` None) or moved to copies."""

    __slots__ = ("copies", "__weakref__")

    def __init__(self):
        self.copies: list[torch.Tensor] | None = None


class _CallGraphs:
    """The two graphs of one call signature and the static tensors they read: copies of the positional tensors (the
    backward graph reads the same buffers, refilled from the saved inputs), and the keyword (layout) tensors pinned at
    capture."""

    def __init__(self, function: functools.partial, kw_spec):
        self.forward_func, self.layer = function.func, function.args[0]
        self.kw_spec = kw_spec
        self.autocast = (torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))
        self.eager_calls = 0
        self.ineligible = False
        self.static_args: tuple | None = None
        # Per positional tensor, the (address, version) of the tensor its static buffer last copied.
        self.loaded: list | None = None
        self.static_kw_leaves: list | None = None
        self.params = [param for param in self.layer.parameters() if param.requires_grad]
        self.forward_graph = self.out_leaves = self.out_spec = None
        self.backward_graph = self.static_grad_outs = self.grads = None
        self.wanted: list[int] = []
        self.new_scope: Callable | None = None
        # The first pass's slots holding the kept outputs (static, in the forward pool), and the call whose outputs
        # are in them now.
        self.kept_slots: dict | None = None
        self.kept: list[torch.Tensor] = []
        self.kept_owner: weakref.ref | None = None
        self.calls_per_forward = 0
        self.calls_in_forward = 0
        self.backwards_seen = -1
        # What a call run without recompute would save: one forward replay's events, and the activation bytes the
        # recompute saved for its backward.
        self.forward_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        self.saved_bytes = 0
        # The calls of a forward, by position, the plan runs without recompute, and their graphs.
        self.uncheckpointed_limit = 0
        self.uncheckpointed: list[_UncheckpointedCall] = []

    def kwargs(self) -> dict:
        return tree_unflatten(self.static_kw_leaves, self.kw_spec)

    def layout_matches(self, kw_leaves: list) -> bool:
        return all(
            not isinstance(live, torch.Tensor) or _layout_matches(live, captured)
            for live, captured in zip(kw_leaves, self.static_kw_leaves, strict=True)
        )

    def load(self, args, reuse: bool = False) -> None:
        """Copy the positional tensors into the static buffers. With ``reuse``, a buffer whose last load was this same
        tensor, unchanged since, keeps its copy: a call's saved inputs live until its backward, so no other tensor
        loaded in between can share their address."""
        loaded = []
        for index, (static, live) in enumerate(zip(self.static_args, args, strict=True)):
            if not isinstance(live, torch.Tensor):
                loaded.append(None)
                continue
            tag = (live.data_ptr(), live._version)
            if not (reuse and self.loaded is not None and self.loaded[index] == tag):
                static.copy_(live)
            loaded.append(tag)
        self.loaded = loaded

    def capture_forward(self, new_scope: Callable, args: tuple, kw_leaves: list) -> bool:
        if _has_hooks(self.layer, self.params):
            raise _Ineligible("module or parameter hooks would not replay")
        if any(isinstance(leaf, torch.Tensor) and not _is_layout(leaf) for leaf in kw_leaves):
            raise _Ineligible("a keyword tensor carries data, not layout")
        nbytes = sum(arg.nbytes for arg in args if isinstance(arg, torch.Tensor))
        # The backward graph's share is reserved here: forward graphs captured up to the budget would leave no room
        # for any backward, and a forward graph without its backward holds its memory for an eager call.
        if not _within_budget(2 * nbytes + _BACKWARD_RESERVE * nbytes):
            return False
        self.static_args = tuple(_static_like(arg) if isinstance(arg, torch.Tensor) else arg for arg in args)
        self.static_kw_leaves = list(kw_leaves)
        self.load(args)
        rng = torch.cuda.get_rng_state()
        self.new_scope = new_scope
        scopes, keeps, buffers = [], [_KEEP_ENABLED], []

        def body():
            scope = new_scope(keeps_outputs=keeps[0])
            scopes.append(scope)
            with torch.no_grad(), scope:
                outputs = self.forward_func(self.layer, *self.static_args, **self.kwargs())
                if buffers:
                    scope.move_kept(buffers)
            return outputs

        def decide_keep():
            # One kept set sits in the pool; each further call per forward holds a copy until its backward.
            kept = sum(tensor.nbytes for tensor in scopes[-1].kept_tensors())
            copies = kept * max(self.calls_per_forward - 1, 0)
            keeps[0] = kept > 0 and _within_budget(kept + copies, fill=_KEEP_MEMORY_FILL)
            if keeps[0]:
                _budget["held"] += kept + copies
                buffers.extend(torch.empty_like(tensor) for tensor in scopes[-1].kept_tensors())
            scopes.clear()

        self.forward_graph, outputs = _capture(body, decide_keep)
        if keeps[0]:
            self.kept_slots = scopes[-1]._slots
            self.kept = scopes[-1].kept_tensors()
        _budget["held"] += nbytes + _BACKWARD_RESERVE * nbytes
        if not torch.equal(rng, torch.cuda.get_rng_state()):
            raise _Ineligible("the call draws random numbers")
        self.out_leaves, self.out_spec = tree_flatten(outputs)
        if not all(isinstance(leaf, torch.Tensor) for leaf in self.out_leaves):
            raise _Ineligible("the call returns a non-tensor")
        return True

    def _claim_kept(self, kept: _Kept) -> None:
        """Hand the pool's kept outputs to ``kept``, first copying out those of a live call still waiting on them."""
        owner = self.kept_owner() if self.kept_owner is not None else None
        if owner is not None and owner is not kept and owner.copies is None:
            owner.copies = [tensor.clone() for tensor in self.kept]
        self.kept_owner = weakref.ref(kept)

    def restore_kept(self, kept: _Kept | None) -> None:
        """Put ``kept``'s outputs back in the pool, where the recompute reads them."""
        if kept is None:
            return
        self._claim_kept(kept)
        if kept.copies is not None:
            torch._foreach_copy_(self.kept, kept.copies)
            kept.copies = None

    def release_kept(self, kept: _Kept | None) -> None:
        if kept is not None and self.kept_owner is not None and self.kept_owner() is kept:
            self.kept_owner = None

    def forward(self, args: tuple) -> tuple[list[torch.Tensor], _Kept | None]:
        kept = None
        if self.kept:
            kept = _Kept()
            self._claim_kept(kept)
        self.load(args)
        if self.forward_events is None and _SKIP_RECOMPUTE_ENABLED:
            self.forward_events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            self.forward_events[0].record()
            self.forward_graph.replay()
            self.forward_events[1].record()
        else:
            self.forward_graph.replay()
        return [leaf.clone() for leaf in self.out_leaves], kept

    def _recompute_and_grad(self, check_leaves: bool) -> tuple:
        inputs = [
            static.detach().requires_grad_(index in self.wanted) if isinstance(static, torch.Tensor) else static
            for index, static in enumerate(self.static_args)
        ]
        scope = self.new_scope.replaying(self.kept_slots) if self.kept_slots else contextlib.nullcontext()
        with scope, torch.enable_grad(), torch.autocast("cuda", enabled=self.autocast[0], dtype=self.autocast[1]):
            outputs = tree_flatten(self.forward_func(self.layer, *inputs, **self.kwargs()))[0]
        roots = [(out, grad) for out, grad in zip(outputs, self.static_grad_outs, strict=True) if out.requires_grad]
        targets = [inputs[index] for index in self.wanted] + self.params
        if check_leaves:
            allowed = {id(target) for target in targets}
            if not _reachable_leaves([out for out, _ in roots]) <= allowed:
                raise _Ineligible("the backward reaches a leaf outside the layer")
        return torch.autograd.grad([out for out, _ in roots], targets, [grad for _, grad in roots], allow_unused=True)

    def capture_backward(self, args: tuple, kept: _Kept | None) -> None:
        self.restore_kept(kept)
        self.wanted = [index for index, arg in enumerate(args) if isinstance(arg, torch.Tensor) and arg.requires_grad]
        nbytes = sum(arg.nbytes for arg in args if isinstance(arg, torch.Tensor))
        _budget["held"] -= _BACKWARD_RESERVE * nbytes
        self.static_grad_outs = [torch.zeros_like(leaf) for leaf in self.out_leaves]
        self.load(args)
        with torch.autograd.graph.saved_tensors_hooks(self._count_saved(), lambda tensor: tensor):
            self._recompute_and_grad(check_leaves=True)
        self.backward_graph, self.grads = _capture(lambda: self._recompute_and_grad(check_leaves=False))
        _budget["held"] += sum(grad.nbytes for grad in self.static_grad_outs)

    def _count_saved(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """A pack hook adding each storage the backward saves to ``saved_bytes``, once, past the layer's own tensors
        and the call's inputs."""
        owned = [*self.layer.parameters(), *self.layer.buffers(), *self.static_args, *self.static_kw_leaves]
        seen = {tensor.untyped_storage().data_ptr() for tensor in owned if isinstance(tensor, torch.Tensor)}

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            storage = tensor.untyped_storage()
            if storage.data_ptr() not in seen:
                seen.add(storage.data_ptr())
                self.saved_bytes += storage.nbytes()
            return tensor

        return pack

    def ms_per_byte(self) -> float:
        start, end = self.forward_events
        return start.elapsed_time(end) / self.saved_bytes

    def eager_backward(self, args: tuple, grad_outs: tuple) -> tuple:
        """The reentrant checkpoint's own backward: recompute on the saved inputs and accumulate into every leaf."""
        inputs = [
            arg.detach().requires_grad_(arg.requires_grad) if isinstance(arg, torch.Tensor) else arg for arg in args
        ]
        with torch.enable_grad(), torch.autocast("cuda", enabled=self.autocast[0], dtype=self.autocast[1]):
            outputs = tree_flatten(self.forward_func(self.layer, *inputs, **self.kwargs()))[0]
        roots = [(out, grad) for out, grad in zip(outputs, grad_outs, strict=True) if out.requires_grad]
        torch.autograd.backward([out for out, _ in roots], [grad for _, grad in roots])
        return tuple(arg.grad if isinstance(arg, torch.Tensor) else None for arg in inputs)

    def backward(self, args: tuple, grad_outs: tuple, kept: _Kept | None) -> tuple:
        self.restore_kept(kept)
        self.load(args, reuse=True)
        for static, grad in zip(self.static_grad_outs, grad_outs, strict=True):
            static.copy_(grad)
        self.backward_graph.replay()
        return _hand_out_grads(self.params, self.wanted, self.grads, len(args))


class _GraphedCheckpoint(torch.autograd.Function):
    """The reentrant checkpoint's contract (inputs saved, the layer recomputed in backward, parameter gradients
    accumulated) with both passes replayed from graphs."""

    @staticmethod
    def forward(ctx, graphs: _CallGraphs, *args):
        ctx.graphs = graphs
        ctx.tensor_positions = [index for index, arg in enumerate(args) if isinstance(arg, torch.Tensor)]
        ctx.non_tensors = {index: arg for index, arg in enumerate(args) if not isinstance(arg, torch.Tensor)}
        ctx.save_for_backward(*(args[index] for index in ctx.tensor_positions))
        ctx.arity = len(args)
        outputs, ctx.kept = graphs.forward(args)
        for output in outputs:
            if not output.is_floating_point():
                ctx.mark_non_differentiable(output)
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_outs):
        graphs: _CallGraphs = ctx.graphs
        args = [ctx.non_tensors.get(index) for index in range(ctx.arity)]
        for index, tensor in zip(ctx.tensor_positions, ctx.saved_tensors, strict=True):
            args[index] = tensor
        kept, ctx.kept = ctx.kept, None
        _graphed_backwards[0] += 1
        _note_peak()
        if graphs.backward_graph is None and not graphs.ineligible:
            try:
                graphs.capture_backward(tuple(args), kept)
            except _Ineligible as reason:
                graphs.ineligible = True
                logger.info(f"Checkpoint graphs: {type(graphs.layer).__name__} stays eager: {reason}")
            except RuntimeError:
                graphs.ineligible = True
                logger.warning(
                    f"Checkpoint graphs: capturing {type(graphs.layer).__name__}'s backward failed", exc_info=True
                )
        try:
            if graphs.backward_graph is None:
                return None, *graphs.eager_backward(tuple(args), grad_outs)
            return None, *graphs.backward(tuple(args), grad_outs, kept)
        finally:
            graphs.release_kept(kept)


class _UncheckpointedCall:
    """One call position of a signature run under plain autograd from two graphs. The grad-enabled forward keeps its
    activations in a pool of its own, which no other graph's capture reuses, and the backward graph reads them, so the
    call is never recomputed. ``pending`` holds the live call whose backward still reads them."""

    def __init__(self, graphs: _CallGraphs, args: tuple):
        self.graphs = graphs
        self.static_args = tuple(_static_like(arg) if isinstance(arg, torch.Tensor) else arg for arg in args)
        self.wanted = [index for index, arg in enumerate(args) if isinstance(arg, torch.Tensor) and arg.requires_grad]
        self.pending: weakref.ref | None = None
        self.load(args)

        def forward():
            leaves = [
                static.detach().requires_grad_(index in self.wanted) if isinstance(static, torch.Tensor) else static
                for index, static in enumerate(self.static_args)
            ]
            autocast = torch.autocast("cuda", enabled=graphs.autocast[0], dtype=graphs.autocast[1])
            with torch.enable_grad(), graphs.new_scope(), autocast:
                return leaves, tree_flatten(graphs.forward_func(graphs.layer, *leaves, **graphs.kwargs()))[0]

        self.forward_graph, (leaves, self.out_leaves) = _capture(forward, pool=torch.cuda.graph_pool_handle())
        if len(self.out_leaves) != len(graphs.out_leaves):
            raise _Ineligible("the grad-enabled forward returns other outputs than the no-grad one")
        self.static_grad_outs = [torch.zeros_like(out) if out.requires_grad else None for out in self.out_leaves]
        roots = [out for out in self.out_leaves if out.requires_grad]
        grad_roots = [grad for grad in self.static_grad_outs if grad is not None]
        targets = [leaves[index] for index in self.wanted] + graphs.params
        # Captured once, as the backward frees the autograd graph (compiled backwards donate their saved buffers, so it
        # cannot be retained), and cold, as the signature's own backward graph already ran these kernels. The freed
        # activations go back to the forward's own pool, where only this call's replays write them.
        self.backward_graph, self.grads = _capture(
            lambda: torch.autograd.grad(roots, targets, grad_roots, allow_unused=True), warm=False
        )

    def load(self, args: tuple) -> None:
        for static, live in zip(self.static_args, args, strict=True):
            if isinstance(live, torch.Tensor):
                static.copy_(live)

    def is_pending(self) -> bool:
        return self.pending is not None and self.pending() is not None

    def forward(self, args: tuple) -> list[torch.Tensor]:
        self.load(args)
        self.forward_graph.replay()
        return [leaf.clone() for leaf in self.out_leaves]

    def backward(self, grad_outs: tuple, arity: int) -> tuple:
        for static, grad in zip(self.static_grad_outs, grad_outs, strict=True):
            if static is not None:
                static.copy_(grad)
        self.backward_graph.replay()
        self.pending = None
        return _hand_out_grads(self.graphs.params, self.wanted, self.grads, arity)


class _Pending:
    """Held by a live call's autograd node; while it lives, its graphs' activations are spoken for."""

    __slots__ = ("__weakref__",)


class _UncheckpointedFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, call: _UncheckpointedCall, *args):
        ctx.call, ctx.arity = call, len(args)
        ctx.pending = _Pending()
        call.pending = weakref.ref(ctx.pending)
        outputs = call.forward(args)
        for output in outputs:
            if not output.is_floating_point():
                ctx.mark_non_differentiable(output)
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_outs):
        _graphed_backwards[0] += 1
        _note_peak()
        return None, *ctx.call.backward(grad_outs, ctx.arity)


_calls: dict[tuple, _CallGraphs] = {}
# Graphed backwards run so far; with the eager recomputes, a signature's calls between two backwards share a forward.
_graphed_backwards = [0]


def _settled_reservation() -> int:
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return torch.cuda.memory_reserved()


def _is_settled(graphs: _CallGraphs) -> bool:
    """Graphed with a backward, ineligible, or left eager by the graph budget."""
    if graphs.ineligible or graphs.backward_graph is not None:
        return True
    return graphs.forward_graph is None and graphs.eager_calls > _EAGER_CALLS_BEFORE_CAPTURE


def _note_peak() -> int:
    _step_peak[0] = max(_step_peak[0], torch.cuda.max_memory_reserved())
    return _step_peak[0]


def _memory_cap() -> int:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory - _SKIP_MEMORY_MARGIN


def _plan_uncheckpointed_calls() -> None:
    """Once every signature is settled, after a full step: the memory a fully graphed step's peak reservation leaves
    under the fill goes to call positions in order of forward milliseconds per saved byte, so a larger batch or
    sequence gets fewer of them."""
    torch.cuda.synchronize()
    room = _memory_cap() - _note_peak()
    _skip_plan["room"], _skip_plan["ratio"] = room, 1.0
    candidates = [
        graphs
        for graphs in _calls.values()
        if graphs.backward_graph is not None and graphs.forward_events is not None and graphs.saved_bytes > 0
    ]
    candidates.sort(key=_CallGraphs.ms_per_byte, reverse=True)
    planned = 0
    for graphs in candidates:
        graphs.uncheckpointed_limit = min(graphs.calls_per_forward, max(int(room // graphs.saved_bytes), 0))
        room -= graphs.uncheckpointed_limit * graphs.saved_bytes
        planned += graphs.uncheckpointed_limit
    logger.info(
        f"Checkpoint graphs: {planned} of {sum(g.calls_per_forward for g in candidates)} call positions run without "
        f"recompute in {_skip_plan['room'] / 2**30:.1f} GiB."
    )


def _uncheckpointed_call(graphs: _CallGraphs, args: tuple) -> _UncheckpointedCall | None:
    """The graphs that run this call without recompute, captured on its signature's first call at this position;
    None when the plan leaves the position checkpointed or its last call's backward has not run."""
    if _skip_plan["room"] is None:
        if not all(_is_settled(other) for other in _calls.values()):
            return None
        _plan_uncheckpointed_calls()
    position = graphs.calls_in_forward - 1
    if position >= graphs.uncheckpointed_limit:
        return None
    if position < len(graphs.uncheckpointed):
        call = graphs.uncheckpointed[position]
        return None if call.is_pending() else call
    need = graphs.saved_bytes * _skip_plan["ratio"]
    over_cap = torch.cuda.memory_allocated() + need > _memory_cap()
    if position > len(graphs.uncheckpointed) or need > _skip_plan["room"] or over_cap:
        graphs.uncheckpointed_limit = len(graphs.uncheckpointed)
        return None
    held, reserved = _budget["held"], _settled_reservation()
    try:
        call = _UncheckpointedCall(graphs, args)
    except (_Ineligible, RuntimeError):
        graphs.uncheckpointed_limit = len(graphs.uncheckpointed)
        logger.warning(
            f"Checkpoint graphs: {type(graphs.layer).__name__} keeps its recompute: capture failed", exc_info=True
        )
        return None
    # The static inputs and gradient buffers outside the two captures count too.
    taken = max(_settled_reservation() - reserved, 0)
    _budget["held"] = held + taken
    _skip_plan["room"] -= taken
    _skip_plan["ratio"] = max(_skip_plan["ratio"], taken / graphs.saved_bytes)
    graphs.uncheckpointed.append(call)
    return call


def _graphs_apply() -> bool:
    if not _ENABLED or not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return False
    return not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1)


def run_graphed_checkpoint(
    function: Callable, args: tuple, new_scope: Callable, eager: Callable[[], object]
) -> object:
    """A reentrant checkpoint of ``function(*args)`` through its signature's graphs, once captured; ``eager()`` (the
    configured checkpoint) on every call a graph cannot serve. ``new_scope`` is the scope class a captured pass
    runs in; its ``recomputes`` counts the eager checkpoints' backwards."""
    if not _graphs_apply() or not isinstance(function, functools.partial) or len(function.args) != 1:
        return eager()
    _note_peak()
    layer = function.args[0]
    if not isinstance(layer, nn.Module):
        return eager()
    kw_leaves, kw_spec = tree_flatten(function.keywords)
    try:
        key = (
            id(layer),
            tuple(_leaf_key(arg) for arg in args),
            tuple(_leaf_key(leaf) for leaf in kw_leaves),
            str(kw_spec),
            torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"),
        )
    except _Ineligible:
        return eager()
    graphs = _calls.get(key)
    if graphs is None:
        graphs = _calls[key] = _CallGraphs(function, kw_spec)
    backwards = _graphed_backwards[0] + new_scope.recomputes
    if graphs.backwards_seen != backwards:
        graphs.backwards_seen, graphs.calls_in_forward = backwards, 0
    graphs.calls_in_forward += 1
    graphs.calls_per_forward = max(graphs.calls_per_forward, graphs.calls_in_forward)
    if graphs.ineligible:
        return eager()
    if graphs.forward_graph is None:
        graphs.eager_calls += 1
        if graphs.eager_calls <= _EAGER_CALLS_BEFORE_CAPTURE:
            return eager()
        try:
            if not graphs.capture_forward(new_scope, args, kw_leaves):
                return eager()
        except _Ineligible as reason:
            graphs.ineligible = True
            logger.info(f"Checkpoint graphs: {type(layer).__name__} stays eager: {reason}")
            return eager()
        except RuntimeError:
            # A host sync or a stream-unsafe op inside the call fails its capture; the call keeps the eager path.
            graphs.ineligible = True
            logger.warning(f"Checkpoint graphs: capturing {type(layer).__name__}'s forward failed", exc_info=True)
            return eager()
    elif not graphs.layout_matches(kw_leaves):
        return eager()
    elif _SKIP_RECOMPUTE_ENABLED and graphs.backward_graph is not None and torch.is_grad_enabled():
        call = _uncheckpointed_call(graphs, args)
        if call is not None:
            return tree_unflatten(list(_UncheckpointedFunction.apply(call, *args)), graphs.out_spec)
    outputs = _GraphedCheckpoint.apply(graphs, *args)
    return tree_unflatten(list(outputs), graphs.out_spec)
