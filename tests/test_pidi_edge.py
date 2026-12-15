import pytest
import torch
import torch.nn.functional as functional

from pidiedge.pidi_edge import (
    PDC_TYPES,
    VARIANTS,
    PixelDifferenceConv2d,
    build_pidi_edge,
    count_parameters,
    pdc_kernel,
    reparameterize,
)


def _reference_pdc(value: torch.Tensor, weight: torch.Tensor, pdc: str) -> torch.Tensor:
    """Direct definitions of the pixel-difference operators (PiDiNet, eq. 2–4)."""
    if pdc == "cv":
        return functional.conv2d(value, weight, padding=1)
    if pdc == "cd":
        # sum_i w_i * (x_i - x_center)
        center = functional.conv2d(value, weight.sum(dim=(2, 3), keepdim=True))
        return functional.conv2d(value, weight, padding=1) - center
    patches = functional.unfold(value, 3, padding=1)  # N, C*9, L
    n, _, length = patches.shape
    channels = value.shape[1]
    patches = patches.view(n, channels, 9, length)
    if pdc == "ad":
        # sum_i w_i * (x_i - x_{i'}) with i' the clockwise neighbour of i
        shift = [1, 2, 5, 0, 4, 8, 3, 6, 7]
        diffs = patches - patches[:, :, shift]
    else:
        raise AssertionError(pdc)
    out = torch.einsum("ock,nckl->nol", weight.flatten(2), diffs)
    return out.view(n, weight.shape[0], *value.shape[-2:])


@pytest.mark.parametrize("pdc", ["cv", "cd"])
def test_pdc_kernel_matches_definition(pdc):
    torch.manual_seed(0)
    value = torch.randn(1, 2, 9, 11)
    weight = torch.randn(4, 2, 3, 3)
    kernel, padding = pdc_kernel(weight, pdc)
    got = functional.conv2d(value, kernel, padding=padding)
    expected = _reference_pdc(value, weight, pdc)
    torch.testing.assert_close(got[..., 1:-1, 1:-1], expected[..., 1:-1, 1:-1], atol=1e-5, rtol=1e-5)


def test_angular_difference_is_a_pure_difference_operator():
    """ad kernels must sum to zero: a flat image gives zero response."""
    torch.manual_seed(0)
    kernel, _ = pdc_kernel(torch.randn(3, 1, 3, 3), "ad")
    torch.testing.assert_close(kernel.sum(dim=(2, 3)), torch.zeros(3, 1), atol=1e-6, rtol=0)


@pytest.mark.parametrize("pdc", ["cd", "ad", "rd"])
def test_difference_operators_ignore_flat_regions(pdc):
    torch.manual_seed(0)
    conv = PixelDifferenceConv2d(2, 3, pdc)
    flat = torch.full((1, 2, 12, 12), 0.7)
    out = conv(flat)
    torch.testing.assert_close(out[..., 2:-2, 2:-2], torch.zeros_like(out[..., 2:-2, 2:-2]), atol=1e-5, rtol=0)


@pytest.mark.parametrize("pdc", PDC_TYPES)
def test_to_conv2d_is_exact(pdc):
    torch.manual_seed(0)
    conv = PixelDifferenceConv2d(4, 4, pdc, groups=4, bias=True)
    value = torch.randn(1, 4, 16, 16)
    torch.testing.assert_close(conv.to_conv2d()(value), conv(value), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize("channels", [3, 6])
def test_variant_shapes_and_reparameterisation(variant, channels):
    torch.manual_seed(0)
    model = build_pidi_edge(variant, input_channels=channels).eval()
    value = torch.rand(1, channels, 37, 50)  # not a multiple of 8
    with torch.no_grad():
        before = model(value)
        logits, aux = model.forward_logits(value)
        reparameterize(model)
        after = model(value)
    assert before.shape == (1, 1, 37, 50)
    assert len(aux) == 5 and all(a.shape == logits.shape for a in aux)
    assert not any(isinstance(m, PixelDifferenceConv2d) for m in model.modules())
    torch.testing.assert_close(after, before, atol=1e-5, rtol=1e-5)


def test_family_is_ordered_and_much_smaller_than_resunet():
    sizes = [count_parameters(build_pidi_edge(v)) for v in ("nano", "small", "base")]
    assert sizes == sorted(sizes)
    assert sizes[-1] < 1_000_000  # ResU-Net Union is 5,078,276


def test_onnx_export_matches_torch(tmp_path):
    onnxruntime = pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    model = reparameterize(build_pidi_edge("nano").eval())
    value = torch.rand(1, 3, 64, 96)
    path = tmp_path / "pidi.onnx"
    torch.onnx.export(
        model, (value,), str(path), input_names=["input_rgb"], output_names=["edge_probability"],
        dynamic_axes={"input_rgb": {2: "h", 3: "w"}, "edge_probability": {2: "h", 3: "w"}},
        opset_version=18, dynamo=False,
    )
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    other = torch.rand(1, 3, 80, 72)
    for sample in (value, other):
        got = session.run(None, {"input_rgb": sample.numpy()})[0]
        with torch.no_grad():
            expected = model(sample).numpy()
        assert abs(got - expected).max() < 1e-4
