# AASIST inference benchmark

For my MSc dissertation in 2021, I built an audio-visual deepfake detector on a budget of about $30 of cloud GPU time. This project goes back to the same problem from a different angle: instead of detection accuracy, it looks at what it costs to run a detector and what limits its performance on a GPU.

I benchmarked [AASIST](https://github.com/clovaai/aasist), an open-source audio deepfake detector, using its official pretrained checkpoint on an NVIDIA T4 in Google Colab.

## Questions

1. How do latency, throughput and cost per clip change with batch size?
2. Which parts of the model take the time, and which of them benefit from batching?

## Notebooks

| Notebook | What it does |
|---|---|
| [`01_batching_benchmark.ipynb`](notebooks/01_batching_benchmark.ipynb) | Times the model at batch sizes 1 to 128 on GPU (1 to 4 on CPU) and estimates cost per clip |
| [`02_profiling.ipynb`](notebooks/02_profiling.ipynb) | Times each module at batch sizes 1, 2, 8 and 32, and lists the most expensive GPU operations |

To reproduce, open a notebook in Colab, choose a T4 GPU runtime and run all cells. Each takes a few minutes.

## Setup

- Model: AASIST, official checkpoint (~298k parameters), FP32, TF32 disabled
- Input: random 64,600-sample clips (about 4 seconds of 16 kHz audio). AASIST takes fixed-length input, so the amount of computation does not depend on the audio content.
- Timing: model forward pass only, inputs already on the device, 3 warm-up runs, CUDA synchronised before and after each run
- Hardware: Tesla T4 (Colab), PyTorch 2.14
- Cost estimate: AWS g4dn.xlarge (1x T4) on-demand price in us-east-1, $0.526/hour, assuming the GPU is fully busy

## Results

### 1. Batching barely helps

| Batch size | Median batch latency (ms) | Throughput (clips/s) | Est. cost per million clips |
|---:|---:|---:|---:|
| 1 | 17.5 | 58.2 | $2.51 |
| 2 | 28.3 | **70.6** | $2.07 |
| 4 | 63.6 | 62.6 | $2.33 |
| 8 | 115.6 | 69.1 | $2.12 |
| 16 | 246.4 | 65.1 | $2.25 |
| 32 | 516.8 | 61.8 | $2.36 |
| 64 | 1128.4 | 56.4 | $2.59 |
| 128 | out of memory | | |

Throughput peaked at batch size 2, only 21% above batch size 1. Larger batches did not improve it, while batch latency grew roughly in proportion to batch size. GPU memory also grew by about 180 MiB per clip, which is why batch 128 ran out of memory on the 15 GB T4.

Full results: [`results/batching_benchmark.csv`](results/batching_benchmark.csv)

### 2. The encoder dominates, and simple operations gain nothing from batching

Time per module (median ms per forward pass):

| Module | Batch 1 | Batch 32 | Share at batch 32 | Per-clip time, batch 32 vs 1 |
|---|---:|---:|---:|---:|
| Encoder (residual conv blocks) | 16.6 | 427.3 | 92% | 0.80 |
| Sinc conv front end | 1.0 | 26.4 | 6% | 0.79 |
| Graph attention layers and pooling (combined) | ~1.5 | ~2.6 | <1% | 0.03 to 0.12 |
| Total | 19.8 | 465.6 | 100% | 0.73 |

The encoder takes over 80% of the time at batch 1 and 92% at batch 32. The graph attention layers are small and get much cheaper per clip with batching, but they are too small to matter overall.

Across the whole model, the operator profiler shows:

| GPU operation | Per-clip time, batch 32 vs 1 |
|---|---:|
| Convolution | 0.76 |
| Max pooling | 0.77 |
| Residual additions | 0.95 |
| ELU activation | 0.98 |
| Batch normalisation | 1.03 |

Element-wise operations such as additions, activations and batch normalisation took about as long per clip at batch 32 as at batch 1. These timings cover the whole model, not only the encoder.

Full results: [`results/profiling_by_module.csv`](results/profiling_by_module.csv), [`results/profiling_by_operation.csv`](results/profiling_by_operation.csv)

## What I think is happening (not yet tested)

Element-wise operations do very little arithmetic per byte of data, so they are usually limited by memory bandwidth rather than compute. The large intermediate activations (about 180 MiB per clip) suggest that even a single clip may keep the GPU's memory system busy, leaving little spare capacity for batching to use. I have not measured memory bandwidth directly, so this is a hypothesis.

## Limitations

- One Colab session on one GPU. Timings varied by around 10% between sessions.
- Random inputs, so these runs say nothing about detection accuracy.
- Forward pass only. Preprocessing, data transfer, queueing and serving overhead are not included.
- CPU results come from Colab's 2 shared vCPUs and are not a fair comparison with a dedicated CPU instance.
- Cost figures are estimates from list prices, not measured billing.

## Next steps

- Measure memory bandwidth and kernel utilisation with Nsight Compute to test the memory-bound hypothesis
- Try operator fusion (`torch.compile`, folding batch norm into convolutions) and measure the effect on the encoder
- Try lower-precision inference (FP16, INT8) and check the accuracy trade-off on real ASVspoof data
- Add a serving layer to measure latency under concurrent requests

## Credit

AASIST: J. Jung et al., "AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks", ICASSP 2022. Code and pretrained weights from [clovaai/aasist](https://github.com/clovaai/aasist) (MIT License). The notebooks download the model at runtime; no model code or weights are included in this repository.
