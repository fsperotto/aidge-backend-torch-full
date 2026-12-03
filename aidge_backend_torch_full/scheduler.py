"""Build and run a Torch execution schedule from an Aidge GraphView."""

from dataclasses import dataclass
from typing import Callable

import aidge_core as ai
import torch
from aidge_backend_torch_ops.catalogue import DTYPES, SUPPORTED_OPERATORS, bind, result_tensors, validate_layout
from aidge_backend_torch_ops.devices import cpu_view, resolve_device


_TENSOR_DTYPES = frozenset(DTYPES.values())


@dataclass(frozen=True)
class _Step:
    label: str
    kernel: Callable
    inputs: tuple[int | None, ...]
    kind: str
    outputs: tuple[int, ...]


def _port(port):
    return port.node, port.index


def _producer_tensor(operator, label, device):
    value = operator.get_output(0)
    if value is None or value.dtype.name not in DTYPES:
        raise ValueError(f"{label}: expected a materialized Producer with a supported dtype")
    try:
        if value.backend != "cpu":
            value = value.clone()
            value.to_backend("cpu")
        return cpu_view(value).to(device=device, copy=True)
    except (BufferError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"{label}: cannot snapshot the Producer") from error


def _graph_device(nodes):
    backends = {node.get_operator().backend() for node in nodes if node.type() != "Producer"}
    if backends == {"cuda"}:
        return "cuda"
    if len(backends) == 1:
        backend = next(iter(backends))
        if backend.startswith("torch_cuda_"):
            return f"cuda:{backend.removeprefix('torch_cuda_')}"
    return "cpu"


class TorchScheduler:
    """Prepare a feed-forward schedule once, then run it on Torch tensors.

    Inputs and the returned tuple follow the graph's port order. Producer values
    and connections are captured at construction.
    """

    def __init__(self, graph, *, device=None):
        if not isinstance(graph, ai.GraphView):
            raise TypeError("graph must be an aidge_core.GraphView")
        nodes = list(graph.get_ordered_nodes())
        if not nodes or len(nodes) != len(graph.get_nodes()):
            raise ValueError("expected a non-empty graph with a complete topological order")

        self._device = resolve_device(_graph_device(nodes) if device is None else device)
        input_ports = [
            (node, index) for node, index in map(_port, graph.get_ordered_inputs())
            if not node.is_optional_input(index)
        ]
        input_slots = {port: slot for slot, port in enumerate(input_ports)}
        output_ports = list(map(_port, graph.get_ordered_outputs()))
        used_outputs = set(output_ports)
        used_outputs.update(_port(port) for node in nodes for port in node.inputs())
        values = {}
        self._input_count = len(input_ports)
        self._steps = []
        self._producers = {}
        for node in nodes:
            kind = node.type()
            label = f"{kind} {node.name()!r}"
            operator = node.get_operator()
            if kind not in SUPPORTED_OPERATORS:
                raise ValueError(f"{label}: unsupported operator")
            if not isinstance(operator, ai.OperatorTensor) or operator.nb_outputs() < 1:
                raise ValueError(f"{label}: expected a tensor operator with outputs")
            output_count = operator.nb_outputs()
            if kind == "MaxPooling2D" and (node, 1) not in used_outputs:
                output_count = 1
            first_slot = len(input_ports) + len(values)
            outputs = tuple(range(first_slot, first_slot + output_count))
            if kind == "Producer":
                self._producers[first_slot] = _producer_tensor(operator, label, self._device)
                values[node, 0] = first_slot
                continue

            inputs = []
            for index, port in enumerate(node.inputs()):
                parent, parent_index = _port(port)
                source = values.get((parent, parent_index))
                if node.parent_is_back_edge(index):
                    raise ValueError(f"{label}: back edge at input {index}")
                if (node, index) in input_slots:
                    inputs.append(input_slots[node, index])
                elif source is not None:
                    inputs.append(source)
                elif parent is None and node.is_optional_input(index):
                    inputs.append(None)
                else:
                    raise ValueError(f"{label}: unresolved connection at input {index}")
            attrs = operator.attr.dict() if operator.attr is not None else {}
            try:
                if operator.nb_inputs():
                    validate_layout(kind, operator.get_input(0))
                kernel = bind(kind, attrs, output_count)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{label}: {error}") from error
            self._steps.append(_Step(label, kernel, tuple(inputs), kind, outputs))
            values.update(((node, index), slot) for index, slot in enumerate(outputs))

        self._producer_storage = {
            tensor.untyped_storage().data_ptr() for tensor in self._producers.values()
        }
        self._slot_count = len(input_ports) + len(values)
        self._output_slots = []
        for port in output_ports:
            if port not in values:
                raise ValueError(f"unresolved graph output {port}")
            self._output_slots.append(values[port])
        if not self._output_slots:
            raise ValueError("the graph has no outputs")

    @property
    def device(self):
        return self._device

    @torch.no_grad()
    def forward(self, *inputs):
        """Evaluate the prepared schedule and return tensors in graph output order."""
        if len(inputs) != self._input_count:
            raise ValueError(f"expected {self._input_count} inputs, got {len(inputs)}")
        for index, value in enumerate(inputs):
            if not isinstance(value, torch.Tensor) or value.dtype not in _TENSOR_DTYPES:
                raise TypeError(f"input {index} must be a Torch tensor with a supported dtype")

        values = [None] * self._slot_count
        values[:self._input_count] = [value.to(self._device) for value in inputs]
        for slot, tensor in self._producers.items():
            values[slot] = tensor
        for step in self._steps:
            args = (values[slot] if slot is not None else None for slot in step.inputs)
            try:
                results = result_tensors(step.kind, step.kernel(*args), len(step.outputs))
            except (IndexError, RuntimeError, TypeError, ValueError) as error:
                raise ValueError(f"{step.label}: Torch kernel failed: {error}") from error
            for slot, result in zip(step.outputs, results):
                values[slot] = result
        outputs = (values[slot] for slot in self._output_slots)
        # Identity, views and direct graph outputs can expose a Producer's storage.
        return tuple(
            value.clone() if value.untyped_storage().data_ptr() in self._producer_storage else value
            for value in outputs
        )

    __call__ = forward
