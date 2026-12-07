# Run a RASH model on CUDA

[Tutorials](index.md) · [Device API](../api.md#devices-and-detached-data)

RASH has an optional FP64 CUDA backend for a dense network built from `Linear`, `ReLU`, mean squared error, and SGD with zero momentum. It runs the forward and backward computations, gradient accumulation, and parameter updates on the GPU. The CPU scheduler still determines the order of backward operations.

## Move the model and batch

Call `to_gpu()` on both the model and the data to select the first visible CUDA GPU. Pass an index to use a different GPU, such as `to_gpu(1)` for the second visible device. `Network::to_gpu()` moves the registered parameters and buffers in its child modules. It returns the same model, and existing tensor aliases see the transfer.

```cpp
model.to_gpu();
batch.to_gpu();
targets.to_gpu();

model.train();
rash::nn::SGD optimizer(model.parameters(), 0.02);
optimizer.zeroGrad();
auto loss = rash::nn::criterion::meanSquaredError(model(batch), targets);
loss.backward();
optimizer.step();

model.infer();
const rash::TensorMeta predictions = model(batch).detach();
```

The typical place to move input data is right after fetching a batch. File readers and `TensorDataLoader` produce CPU data. A training step uses targets on the same device as the batch. Move tensors before forward or after backward has consumed the graph.

`detach()` returns an owning CPU `TensorMeta` snapshot and waits for the device copy to finish. Use it for reporting or to hand predictions to CPU metrics. The original tensor stays on the GPU with its gradient tracking intact. To move the original tensor or model back, call `to_cpu()`.

The two-convolution cat/dog example uses operations outside this first CUDA path. `Conv2d`, general tensor arithmetic, cross entropy, Adam, and SGD with momentum require CPU tensors. Unsupported operations report an error. Move the model to the CPU before using the current checkpoint routines.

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
