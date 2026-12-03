# Aidge full-graph Torch backend

Execute an Aidge feed-forward graph with Torch tensors at its boundaries and between operators. `TorchScheduler` prepares the topological order, resolves ports, and snapshots the Producer tensors on the selected device. It uses the [same 66 operator implementations](https://github.com/fsperotto/aidge-backend-torch-ops#supported-operators) as the native-scheduler Torch backend.

## Install

Install PyTorch for the target device first, then run `python -m pip install .`. The package pins the shared Torch kernels to a Git commit of `aidge-backend-torch-ops`. For development, install `.[test]` and run `python -m pytest`.

## Run a graph

```python
import aidge_core as ai
import torch

from aidge_backend_torch_full import TorchScheduler

graph = ai.Add("sum") >> ai.ReLU("activation")
run = TorchScheduler(graph, device="cpu")

(result,) = run(torch.tensor([-2., 3.]), torch.tensor([1., 4.]))
print(result)  # tensor([0., 7.])
```

`device="cpu"`, `device="cuda"`, or `device="cuda:1"` overrides the graph default. Without an override, a uniform Aidge `cuda` backend selects CUDA, a uniform Torch CUDA backend selects its registered GPU, and other graph configurations default to CPU. An unavailable device raises an error.

Inputs are moved to `run.device` when needed. Intermediate tensors and outputs stay on that device. A few operators that read shape tensors as Python values, such as Resize and Reshape, can synchronize the device. Execution uses eager Torch with gradient recording disabled around the schedule.

Inputs and outputs follow the graph's port order. Runtime shapes can change as allowed by the graph. Materialize weights and other Producers before constructing the scheduler. Rebuild the schedule to pick up graph, attribute, or parameter changes. For execution through Aidge's `SequentialScheduler`, use [aidge-backend-torch-ops](https://github.com/fsperotto/aidge-backend-torch-ops).
