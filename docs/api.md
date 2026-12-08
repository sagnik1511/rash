# API reference

[Quickstart](quickstart.md) · [Architecture](architecture.md) · [Tutorials](tutorials/index.md)

Include `rash/rash.hpp` for the umbrella API or the narrower header shown on each page. Tensor and neural-network programs link a CBLAS provider such as OpenBLAS. The evaluation and file-reader pages describe their own dependencies.

| Topic | What you will find |
| --- | --- |
| <span id="tensor"></span><span id="slicing-and-axis-order"></span><span id="initialization"></span><span id="tensormeta"></span>[Tensors and layout](api/tensors.md) | Create tensors, inspect storage, change shapes, and work with gradients. |
| <span id="unary-math"></span><span id="two-argument-arctangent"></span><span id="activations"></span>[Tensor math and activations](api/math.md) | Broadcast operands, multiply matrices, and apply differentiable functions. |
| <span id="dataloader"></span><span id="tensordataloader"></span>[Data loaders](api/data-loaders.md) | Fetch indexed samples and return generic batches or a single tensor batch. |
| <span id="file-readers"></span><span id="dataset-transforms"></span>[File readers and transforms](api/file-readers.md) | Read CSV, Parquet, text, images, and audio and prepare samples for training. |
| <span id="network-and-linear"></span><span id="save-and-load-a-checkpoint"></span>[Networks and checkpoints](api/networks.md) | Define a model, run it in training or inference mode, and save registered state. |
| <span id="convolution-attention-batchnorm-and-dropout"></span><span id="fold-batchnorm-for-inference"></span><span id="conv1d-and-recurrent-layers"></span>[Convolution, attention, and sequence layers](api/spatial-sequence.md) | Look up shape contracts for convolution, attention, and recurrent models. |
| <span id="pooling"></span><span id="adaptive-pooling-and-shape-layers"></span><span id="embedding-and-normalization"></span>[Pooling, shape, and feature layers](api/shape-feature.md) | Pool or resize feature maps, reshape tensors, embed tokens, and normalize features. |
| <span id="loss-functions"></span><span id="cross-entropy-loss"></span><span id="optimizers"></span>[Losses and optimizers](api/training.md) | Choose a scalar objective and update registered parameters. |
| <span id="classification-metrics"></span>[Classification and loss metrics](api/metrics.md) | Turn scores into classes and accumulate evaluation statistics. |
| <span id="devices-and-detached-data"></span>[Devices and CUDA](api/devices.md) | Select CPU or GPU, move model state, and retrieve host snapshots. |
