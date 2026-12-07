# Run a RASH model on CUDA

[Tutorials](index.md) · [Device API](../api/devices.md#devices-and-detached-data)

RASH has an optional FP64 CUDA backend for a dense network built from `Linear`, `ReLU`, mean squared error, and SGD with zero momentum. It runs the forward and backward computations, gradient accumulation, and parameter updates on the GPU. The CPU scheduler still determines the order of backward operations.

## When CUDA helps

A dense layer performs the same multiply-and-add work across many examples and output features. CUDA runs these matrix products in parallel and reuses the previous layer's result in device memory. The GPU pays a cost for starting kernels and moving data between host and device. Larger batches and wider layers give each launch more work. Tiny models, single-example inference, and workloads dominated by reading or decoding files are candidates for a CPU comparison.

![Kaggle T4 training speedup over one OpenBLAS thread at fixed model width. At batch 32,768, resident training was 9.00 times as fast and training with per-batch transfers was 4.09 times as fast.](../diagrams/cuda-batch-speedup.svg)

In this sweep, the resident run placed inputs and targets on the GPU before timing. The transfer run prepared, uploaded, and read back results every step. Use the transfer case to estimate the cost of feeding batches from a CPU loader. Compare on the same model, precision, and workload with the CPU thread count you expect to use. See the [Kaggle results](../performance.md#kaggle-cuda-dense-benchmarks) for timings and profiler details.

## Where the work runs

![The CPU prepares batches and schedules the autograd graph. Model parameters, activations, and gradients stay in GPU memory during the step. Upload and host reads cross the device boundary.](../diagrams/cuda-training-placement.svg)

Move the model once, then upload each input batch and target batch from `TensorDataLoader` as needed. The forward pass, loss, gradient calculations, and plain SGD updates operate on device buffers. Keep intermediate tensors on that device and fetch a snapshot when you need a metric, a prediction, or a loss value for logging. Uploads and host reads can wait on the CUDA stream, so a read in every training step changes the measured latency.

## Move the model and batch

Call `to_gpu()` on the model and tensors to select the first visible CUDA GPU. Pass the same explicit index to all of them to use another device. Each model invocation uses one device. `Network::to_gpu()` moves registered parameters and buffers recursively, and existing tensor aliases see the move. Switching between GPUs currently stages the data through host memory.

```cpp
#include <iomanip>
#include <iostream>
#include <string_view>

#include "rash/nn.hpp"

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "gpu")) {
        std::cerr << "Usage: cuda-example [gpu]\n";
        return 1;
    }

    rash::nn::Linear model(1, 1);
    model.weight().updateData(rash::TensorMeta({0}, {1, 1}));
    rash::Tensor batch({-1, 0, 1}, {3, 1}, false, "inputs");
    rash::Tensor targets({-1, 1, 3}, {3, 1}, false, "targets");

    if (argc == 2) {
        model.to_gpu();
        batch.to_gpu();
        targets.to_gpu();
    }

    model.train();
    rash::nn::SGD optimizer(model.parameters(), 0.3);
    for (int step = 0; step < 40; ++step) {
        optimizer.zeroGrad();
        auto loss = rash::nn::criterion::meanSquaredError(model(batch), targets);
        loss.backward();
        optimizer.step();
    }

    model.infer();
    const rash::TensorMeta predictions = model(batch).detach();
    std::cout << std::fixed << std::setprecision(3);
    for (const double value : predictions.rawData) std::cout << value << '\n';
}
```

Use the [tutorial build command](index.md#build-and-run-a-lesson) for the CPU version. For the GPU version, save this example as `build/cuda-example.cpp` and [build the CUDA library on Kaggle](#test-and-benchmark-on-kaggle) first. Then run the commands below from the repository root.

```sh
cuda_lib=/usr/local/cuda/targets/x86_64-linux/lib
c++ -std=c++20 -O2 -DRASH_ENABLE_CUDA -I. $(pkg-config --cflags-only-I openblas) \
  build/cuda-example.cpp build/kaggle-cuda/librash_cuda.a \
  -L"$cuda_lib" -Wl,-rpath,"$cuda_lib" -lcublas -lcudart \
  $(pkg-config --libs openblas) -o build/cuda-example
OPENBLAS_NUM_THREADS=1 build/cuda-example gpu
```

The example prints `-1.000`, `1.000`, and `3.000` on separate lines.

| Situation | Handling |
| --- | --- |
| Select a device | Use `to_gpu(index)` for the model, inputs, and targets. Check a tensor with `device_idx()`, which returns `-1` on CPU. |
| Read a value | `detach()` waits for the copy and returns an owning CPU `TensorMeta`. Use it for CPU metrics. `fetchData()` and `fetchGrad()` also return host snapshots. The original tensor keeps its device and gradient tracking. |
| Change device or save a checkpoint | Move model state and batches between training steps, after backward has consumed the current graph. Call `model.to_cpu()` for the current checkpoint routines. |
| Use CPU-only operations | Convolution, cross entropy, Adam, and general tensor arithmetic currently require CPU tensors. Keep a model using these operations on the CPU. Unsupported CUDA operations and mixed-device operands report errors. |
| Build for an NVIDIA runtime | Use `RASH_ENABLE_CUDA=ON` with CUDA Toolkit 12 or newer and a device that supports stream-ordered allocation. A CPU build reports an error on `to_gpu()`. |

## Test and benchmark on Kaggle

Select an NVIDIA GPU runtime and enable Internet for cloning the repository and installing dependencies. Run from a checkout containing the CUDA changes. The recorded results used `feature/cuda` at `6dcb504`, CUDA 13.0, and the first visible Tesla T4.

```bash
%%bash
set -euo pipefail
cd /kaggle/working/rash
export PATH="/usr/local/cuda/bin:$PATH"
nvidia-smi
nvcc --version
pkg-config --modversion openblas

arch=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader | tr -d '.[:space:]')
cmake -S . -B build/kaggle-cuda \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 \
  -DCMAKE_CUDA_ARCHITECTURES="$arch" \
  -DRASH_ENABLE_CUDA=ON -DRASH_BUILD_BACKEND_BENCHMARK=ON -DBUILD_TESTING=ON
cmake --build build/kaggle-cuda --target cudaTensorTests rashBackendBench --parallel 2
./build/kaggle-cuda/cudaTensorTests

python3 benchmarks/compare_backends.py build/kaggle-cuda/rashBackendBench \
  --batch 128 --width 256 --steps 40 --repeats 5 --cpu-threads 1 --device 0
```

On an image without OpenBLAS development files, install `libopenblas-dev` and `pkg-config` before configuring. The CUDA test compares predictions, losses, and gradients with the CPU path. With more than one visible GPU, it also exercises migration to the second device.

## Test and benchmark in Colab

The [Kaggle T4 results](../performance.md#kaggle-cuda-dense-benchmarks) show the measured CPU and CUDA timings, phase breakdown, and run settings.

Select a GPU runtime and open a checkout containing the CUDA changes. Run this in a notebook cell, with the path in the first line set to the repository checkout. The commands require an NVIDIA GPU with stream-ordered memory allocation support and CUDA Toolkit 12 or newer with `nvcc`. The default build targets compute capability 7.5 and includes PTX for newer GPUs.

```bash
%%bash
set -euo pipefail
cd /content/rash
nvidia-smi
nvcc --version
apt-get update -qq
apt-get install -y -qq libopenblas-dev pkg-config

cmake -S . -B build/colab-cuda \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 \
  -DRASH_ENABLE_CUDA=ON -DRASH_BUILD_BACKEND_BENCHMARK=ON
cmake --build build/colab-cuda --target rashBackendBench cudaTensorTests --parallel 2
ctest --test-dir build/colab-cuda -L '^cuda$' --output-on-failure

python3 benchmarks/compare_backends.py build/colab-cuda/rashBackendBench \
  --batch 128 --width 256 --steps 40 --repeats 3
```

The test should report **Passed** on a GPU runtime. A skipped test indicates the process could not access a usable CUDA device. The comparison alternates CPU and GPU runs and checks that their result checksums match. It reports median milliseconds per step and the CPU/CUDA ratio for training and inference.

| Mode | What the timing includes |
| --- | --- |
| Resident | Input and target tensors placed before timing. The timer includes forward, and for training it also includes gradient reset, backward, and SGD. |
| Transfer | Each timed batch includes host input preparation, upload to GPU when selected, and a detached host result. The model stays on its selected device. |

Both modes exclude model setup and five warmup steps. The CUDA timer waits for the stream at the end so queued work counts toward elapsed time. Vary `--batch` and `--width` to find where the GPU starts to help. The default uses one OpenBLAS thread. Set `--cpu-threads` to match the CPU configuration you want to compare.

For the output of a single run, including setup time and samples per second, use the benchmark directly.

```sh
OPENBLAS_NUM_THREADS=1 build/colab-cuda/rashBackendBench cpu train 128 256 40 resident
OPENBLAS_NUM_THREADS=1 build/colab-cuda/rashBackendBench cuda train 128 256 40 resident 0
```
