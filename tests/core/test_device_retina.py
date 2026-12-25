"""Check tensor pooling against the CPU oracle on identical eye images."""

import numpy as np
import pytest

from flygym.vision.retina import Retina


def pool_cpu(retina, frames):
    values = [
        retina.fisheye_image_to_hex_pxls(frame)
        for frame in frames.reshape(-1, *frames.shape[-3:])
    ]
    return np.stack(values).reshape(*frames.shape[:-3], retina.num_ommatidia_per_eye, 2)


@pytest.fixture(scope="module")
def retina():
    return Retina()


@pytest.fixture(scope="module")
def edge_retina():
    # At 4x demagnification the center maps into the source, the top row outside.
    # Bin 1 is wholly out of bounds. Exactly half of bin 2 receives light.
    ids = np.zeros((8, 8), dtype=np.int16)
    ids[0, 0] = 1
    ids[0, 1] = ids[4, 4] = 2
    ids[4, 5] = 3
    return Retina(
        nrows=8,
        ncols=8,
        zoom=0.25,
        distortion_coefficient=0.0,
        ommatidia_id_map=ids,
        pale_type_mask=np.array([0, 0, 1]),
    )


@pytest.fixture(scope="module")
def input_pixels(retina):
    lookup = retina._fisheye_lookup
    ids = retina.ommatidia_id_map.ravel()
    valid = (ids > 0) & (lookup >= 0)
    hits = np.bincount(lookup[valid], minlength=ids.size)
    repeated = np.argmax(hits)
    assert hits[repeated] > 1
    # Choose a raw pixel sampled by the lens only outside the ommatidial lattice.
    background_sources = lookup[(ids == 0) & (lookup >= 0)]
    masked = background_sources[hits[background_sources] == 0]
    assert masked.size > 0
    return repeated, masked[0]


COLORS = {
    "black": (0, 0, 0),
    "constant": (37, 113, 191),
    "white": (255, 255, 255),
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
}


@pytest.fixture(
    scope="module",
    params=[*COLORS, "single_pixel", "masked_pixel", "seeded_stereo_batch"],
)
def case(request, retina, input_pixels):
    name = request.param
    shape = (retina.nrows, retina.ncols, 3)
    if name == "seeded_stereo_batch":
        # Each world and eye has its own input. A world or eye permutation fails.
        frames = np.random.default_rng(6012).integers(
            256, size=(3, 2, *shape), dtype=np.uint8
        )
    else:
        frames = np.zeros(shape, dtype=np.uint8)
        if name in COLORS:
            frames[...] = COLORS[name]
        else:
            repeated, ignored = input_pixels
            index = repeated if name == "single_pixel" else ignored
            frames.reshape(-1, 3)[index] = 255
    return name, frames, pool_cpu(retina, frames)


def test_cpu_fixtures(case, retina, input_pixels):
    name, frames, expected = case
    assert expected.shape == (*frames.shape[:-3], retina.num_ommatidia_per_eye, 2)
    assert expected.dtype == np.float64
    assert np.all(np.isfinite(expected))
    bins = np.arange(retina.num_ommatidia_per_eye)
    channel = retina.pale_type_mask
    assert np.count_nonzero(expected[..., bins, 1 - channel]) == 0

    ids = retina.ommatidia_id_map.ravel()
    lookup = retina._fisheye_lookup
    valid = (ids != 0) & (lookup >= 0)
    if name in COLORS:
        hits = np.bincount(ids[valid] - 1, minlength=len(bins))
        active = np.asarray(COLORS[name])[channel + 1] / 255
        active *= hits / retina.num_pixels_per_ommatidia
        np.testing.assert_allclose(expected[bins, channel], active, atol=1e-12, rtol=0)
    elif name == "single_pixel":
        repeated, _ = input_pixels
        hits = np.bincount(ids[valid & (lookup == repeated)] - 1, minlength=len(bins))
        np.testing.assert_allclose(
            expected[bins, channel],
            hits / retina.num_pixels_per_ommatidia,
            atol=1e-12,
            rtol=0,
        )
    elif name == "masked_pixel":
        assert np.count_nonzero(expected) == 0
    else:
        assert np.all(expected >= 0) and np.all(expected <= 1.0 + 1e-12)
        assert all(np.any(left != right) for left, right in expected)


def test_cpu_partial_and_empty_bins(edge_retina):
    white = np.full((8, 8, 3), 255, dtype=np.uint8)
    np.testing.assert_array_equal(
        pool_cpu(edge_retina, white), [[0.0, 0.0], [0.5, 0.0], [0.0, 1.0]]
    )


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def device(request):
    torch = pytest.importorskip("torch")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return torch.device(request.param)


@pytest.fixture(scope="module")
def device_retina(retina, device):
    from flygym.vision.device_retina import DeviceRetina

    return DeviceRetina(retina, device)


def assert_pool(retina, pooler, device, name, frames, expected, normalized):
    import torch

    source = torch.from_numpy(frames).to(device)
    if normalized:
        # Match FlyGym's packed RGB unpacker: byte * float32(1/255).
        source = source.to(torch.float32) * float(np.float32(1.0 / 255.0))
    output = pooler.pool(source)
    assert output.device == source.device
    assert output.dtype == torch.float64
    assert tuple(output.shape) == expected.shape
    actual = output.cpu().numpy()
    error = np.max(np.abs(actual - expected))
    # The oracle divides every term in double precision before summing. An
    # exact integer sum followed by division can differ by up to O(n * eps)
    # for n samples in [0, 1]. Use a bound specific to this retina.
    atol = (retina.num_pixels_per_ommatidia.max() + 3) * np.finfo(np.float64).eps
    print(
        f"{name} {source.dtype} {source.device}: max_abs={error:.4g}, atol={atol:.4g}"
    )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)
    # All omitted samples/receptors must stay exactly black.
    assert np.count_nonzero(actual[expected == 0]) == 0


@pytest.mark.parametrize("normalized", [False, True], ids=["uint8", "normalized-f32"])
def test_device_parity(retina, device_retina, device, case, normalized):
    name, frames, expected = case
    assert_pool(retina, device_retina, device, name, frames, expected, normalized)


def test_device_partial_and_empty_bins(edge_retina, device):
    from flygym.vision.device_retina import DeviceRetina

    white = np.full((8, 8, 3), 255, dtype=np.uint8)
    pooler = DeviceRetina(edge_retina, device)
    assert_pool(
        edge_retina,
        pooler,
        device,
        "partial_and_empty",
        white,
        pool_cpu(edge_retina, white),
        False,
    )
