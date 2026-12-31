# Reproducing LoRA on SST-2

I reproduced the RoBERTa-base SST-2 comparison from Table 2 of [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). I implemented the adapters in PyTorch and ran full fine-tuning and LoRA on a laptop RTX 4060.

## Results

All local scores are the best SST-2 validation accuracy observed during a single run.

| Run | Epochs | Trainable parameters | Best accuracy | Best epoch |
| --- | ---: | ---: | ---: | ---: |
| Full fine-tuning | 3 | 124,647,170 | 94.15% | 2 |
| LoRA, short run | 3 | 887,042 | 94.15% | 3 |
| LoRA, longer run | 60 | 887,042 | 94.95% | 30 |

Both three-epoch runs reached 94.15%. LoRA trained 0.71% as many parameters, including the classifier. The longer LoRA run reached 94.95% and ended at 94.04% in epoch 60.

Table 2 reports 94.8% for full fine-tuning from prior work and 95.1 ± 0.2% for LoRA. My longer LoRA run was 0.15 percentage points below the paper's reported median. The paper takes the best epoch from each of five seeds and reports the median. I ran the longer configuration once. [Paper, Table 2 and Appendix D.1](https://arxiv.org/pdf/2106.09685v2)

## Setup

Both notebooks use `FacebookAI/roberta-base` and the `stanfordnlp/sst2` dataset. I trained on the 67,349 training examples and evaluated accuracy on the 872 validation examples. Both use AdamW, batch size 16, and dynamic padding.

My `LoRaLinear` wrapper adds the scaled low-rank update `(alpha / r) * (x @ A.T @ B.T)` to a frozen linear layer. I initialized `A` with small random values and `B` to zero so the adapter starts with a zero update. I froze the RoBERTa backbone, added rank-8 adapters to the query and value projections in all 12 layers, and trained the adapters and classification head. The adapters account for 294,912 parameters, which round to the paper's displayed 0.3M. My total also includes 592,130 classifier parameters.

| Setting | Full fine-tuning | Short LoRA | Longer LoRA |
| --- | --- | --- | --- |
| Learning rate | `2e-5` | `2e-4` | `5e-4` |
| Schedule | Constant | Constant | 6% warmup, then linear decay |
| Maximum sequence length | 128 | 128 | 512 |
| LoRA alpha | — | 16 | 8 |

An earlier short LoRA run used `2e-5` because the training cell recreated the optimizer. It reached 92.89%. After setting the training optimizer to `2e-4`, the next run reached 94.15%.

The longer run follows the settings in Appendix D.1 and Table 9 on one GPU. Its notebook uses pinned memory, non-blocking batch transfers, and one validation accuracy transfer to the CPU per epoch. I did not measure the speedup from these changes. The notebook records per-epoch scores and does not save the best-epoch weights.

## Notebooks

- [LoRa.ipynb](LoRa.ipynb) contains the full fine-tuning baseline and the three-epoch LoRA experiment.
- [LoRa-Repro.ipynb](LoRa-Repro.ipynb) contains the 60-epoch LoRA run.

Run the notebooks top to bottom in a CUDA-enabled Python environment with PyTorch, Transformers, and Datasets installed.
