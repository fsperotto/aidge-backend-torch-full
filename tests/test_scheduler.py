import aidge_core as ai
import numpy as np
import pytest
import torch

from aidge_backend_torch_full import TorchScheduler


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_split_nonzero_ports_and_mixed_dtype_producer(device):
    split = ai.Split(2, axis=-1, split=[1, 2])
    gather = ai.Gather(axis=1)
    indices = ai.Producer(ai.Tensor(np.array([1, 0], dtype=np.int64)), "indices")
    split.link_to(gather, 1, 0)
    indices.link_to(gather, 0, 1)
    graph = ai.GraphView().push(split, gather, indices)
    graph.set_ordered_outputs([ai.Port(gather, 0), ai.Port(split, 0)])
    run = TorchScheduler(graph, device=device)
    for rows in (1, 5):
        x = torch.arange(rows * 3, dtype=torch.int32).reshape(rows, 3)
        gathered, first = run(x)
        assert gathered.device == first.device == torch.device(device)
        torch.testing.assert_close(gathered.cpu(), x[:, [2, 1]])
        torch.testing.assert_close(first.cpu(), x[:, :1])


def test_scalar_producer_through_identity_is_protected():
    producer = ai.Producer(ai.Tensor(np.array(True)))
    run = TorchScheduler(producer >> ai.Identity())
    (value,) = run()
    assert value.shape == () and value.dtype == torch.bool and value.item()
    value.fill_(False)
    assert run()[0].item()


def test_runtime_shape_tensor_drives_reshape():
    shape = ai.Shape()
    reshape = ai.Reshape()
    shape.link_to(reshape, 0, 1)
    graph = ai.GraphView().push(shape, reshape)
    graph.set_ordered_inputs([ai.Port(shape, 0), ai.Port(reshape, 0)])
    run = TorchScheduler(graph)
    assert run.device == torch.device("cpu")
    for batch in (2, 5):
        dimensions = torch.empty((batch, 3))
        data = torch.arange(batch * 3, dtype=torch.float32)
        (result,) = run(dimensions, data)
        torch.testing.assert_close(result, data.reshape(batch, 3))


def test_device_override_and_torch_dtype_validation():
    run = TorchScheduler(ai.GraphView().push(ai.Erf()), device="cpu")
    with pytest.raises(TypeError, match="supported dtype"):
        run(np.array([0.1], dtype=np.float32))
    with pytest.raises(ValueError, match="expected 1 inputs"):
        run()
    torch.testing.assert_close(run(torch.zeros(3))[0], torch.zeros(3))
