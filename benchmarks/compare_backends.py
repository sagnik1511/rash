"""Compare CPU and CUDA RASH benchmark runs on the same host."""
import argparse
import math
import os
from pathlib import Path
import statistics
import subprocess


def measure(binary, backend, mode, batch, width, steps, placement, gpu, env):
    command = [str(binary), backend, mode, str(batch), str(width), str(steps), placement]
    if backend == "cuda":
        command.append(str(gpu))
    result = subprocess.check_output(command, env=env, text=True)
    return dict(item.split("=", 1) for item in result.split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=1)
    args = parser.parse_args()
    if min(args.batch, args.width, args.steps, args.repeats, args.cpu_threads) < 1 or args.device < 0:
        parser.error("Sizes, repeats, and threads must be positive. Device index must be nonnegative.")

    binary = args.binary.resolve(strict=True)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": str(args.cpu_threads)}
    print(f"batch={args.batch} width={args.width} steps={args.steps} "
          f"repeats={args.repeats} OpenBLAS_threads={args.cpu_threads} CUDA_device={args.device}", flush=True)
    for mode in ("infer", "train"):
        for placement in ("resident", "transfer"):
            durations = {"cpu": [], "cuda": []}
            for repeat in range(args.repeats):
                backends = ("cpu", "cuda") if repeat % 2 == 0 else ("cuda", "cpu")
                outputs = {
                    backend: measure(binary, backend, mode, args.batch, args.width, args.steps,
                                     placement, args.device, env)
                    for backend in backends
                }
                cpu_sum, cuda_sum = (float(outputs[backend]["checksum"]) for backend in ("cpu", "cuda"))
                if not math.isclose(cpu_sum, cuda_sum, rel_tol=1e-8, abs_tol=1e-8):
                    raise SystemExit(f"{mode}/{placement} checksum mismatch: CPU {cpu_sum}, CUDA {cuda_sum}")
                for backend, output in outputs.items():
                    durations[backend].append(float(output["ms_per_step"]))
            cpu = statistics.median(durations["cpu"])
            cuda = statistics.median(durations["cuda"])
            print(f"{mode:5} {placement:8} CPU {cpu:9.3f} ms/step  CUDA {cuda:9.3f} ms/step"
                  f"  CPU/CUDA {cpu/cuda:6.2f}×", flush=True)


if __name__ == "__main__":
    main()
