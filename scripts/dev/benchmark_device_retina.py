"""Benchmark warm pooling for paired eye frames, including host transfer baselines."""

import argparse
import statistics
from functools import partial
from time import perf_counter_ns

import numpy as np
import torch

from flygym.vision.device_retina import DeviceRetina
from flygym.vision.retina import Retina


def measure(run, expected, atol, device, warmup, repeats):
    result = run()
    actual = result.cpu().numpy() if isinstance(result, torch.Tensor) else result
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)
    del actual, result

    for _ in range(warmup):
        run()
    if device is not None:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    times_ns = []
    for _ in range(repeats):
        start = perf_counter_ns()
        result = run()
        if device is not None:
            torch.cuda.synchronize(device)
        times_ns.append(perf_counter_ns() - start)
        del result
    peak = torch.cuda.max_memory_allocated(device) if device is not None else 0
    return statistics.median(times_ns) / 1e6, peak / 2**20


def benchmark(retina, batch, args):
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    shape = (batch, 2, retina.nrows, retina.ncols, 3)
    frames = rng.integers(256, size=shape, dtype=np.uint8)

    def pool_cpu(images):
        result = np.empty((batch, 2, retina.num_ommatidia_per_eye, 2), dtype=np.float64)
        for index in np.ndindex(batch, 2):
            result[index] = retina.fisheye_image_to_hex_pxls(images[index])
        return result

    reference = pool_cpu(frames)
    atol = (retina.num_pixels_per_ommatidia.max() + 3) * np.finfo(np.float64).eps

    def record(name, run, timing_device=device):
        latency, peak = measure(
            run, reference, atol, timing_device, args.warmup, args.repeats
        )
        print(f"{batch:>6}  {name:<38} {latency:>10.3f} {peak:>9.2f}")

    record("CPU uint8 pooling", lambda: pool_cpu(frames), None)
    gpu_bytes = torch.from_numpy(frames).to(device)

    def pool_bytes_on_cpu(buffer, copy_back=False):
        result = pool_cpu(buffer.cpu().numpy())
        return torch.from_numpy(result).to(device) if copy_back else result

    record("GPU uint8 to CPU + pool", partial(pool_bytes_on_cpu, gpu_bytes))
    record(
        "GPU uint8 to CPU + pool + copy-back",
        partial(pool_bytes_on_cpu, gpu_bytes, copy_back=True),
    )
    pooler = DeviceRetina(retina, device)
    record("GPU uint8 pooling", partial(pooler.pool, gpu_bytes))

    # Match FlyGym's unpack of raw RGB bytes to normalized float32 vectors.
    rgb = gpu_bytes.to(torch.float32).mul_(float(np.float32(1 / 255)))
    del gpu_bytes
    record("GPU float RGB pooling", partial(pooler.pool, rgb))
    del pooler

    def host_pool():
        # Warp video scales on device, transfers float RGB, then truncates to uint8.
        return pool_cpu((rgb * 255).cpu().numpy().astype(np.uint8))

    record("GPU RGB to CPU + pool", host_pool)
    record(
        "GPU RGB to CPU + pool + copy-back",
        lambda: torch.from_numpy(host_pool()).to(device),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=51)
    parser.add_argument("--seed", type=int, default=1883)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if min(args.batches) < 1 or args.warmup < 1 or args.repeats < 1:
        parser.error("batches, warmup, and repeats must be positive")
    if torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
        parser.error("this benchmark requires a CUDA-enabled PyTorch installation")
    retina = Retina()
    print(f"{torch.cuda.get_device_name(args.device)}, torch {torch.__version__}")
    print("Worlds  Operation                               Median ms  Peak MiB")
    with torch.inference_mode():
        for batch in args.batches:
            benchmark(retina, batch, args)


if __name__ == "__main__":
    main()
