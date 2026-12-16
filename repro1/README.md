# Adam: A Method for Stochastic Optimization — Paper Reproduction

An independent implementation and experimental reproduction of **Adam: A Method for Stochastic Optimization** by Diederik P. Kingma and Jimmy Ba (2014).

This project focuses on implementing Adam from scratch, verifying its numerical correctness, investigating its hyperparameter sensitivity, and reproducing the multilayer neural network optimizer comparison from Section 6.2 of the original paper.

**Original paper:** https://arxiv.org/abs/1412.6980

## Objectives

- Implement the Adam optimization algorithm from scratch using PyTorch tensors.
- Verify numerical correctness against PyTorch's built-in Adam optimizer.
- Investigate the influence of learning rate and momentum parameters on convergence.
- Compare Adam with other optimization algorithms under tuned hyperparameter configurations.
- Reproduce the MNIST training convergence experiment presented in Figure 2(a).

## Adam Implementation

Adam combines exponential moving averages of gradients and squared gradients to compute adaptive parameter updates.

The implementation includes:

- First and second moment estimation.
- Bias correction.
- Adaptive per-parameter learning rates.
- Independent timestep tracking for each parameter.
- Handling parameters without gradients.
- Gradient updates without automatic differentiation.

The optimizer was implemented without using `torch.optim.Adam` internally.

## Implementation Verification

The custom implementation was compared against PyTorch's official Adam optimizer using identical initial parameters and gradients over 1,000 optimization steps.

| Metric | Result |
|---|---:|
| Optimization steps | 1,000 |
| Maximum parameter difference | 0.0 |
| `torch.allclose()` | True |

Additional neural network training experiments demonstrated closely matching convergence between the custom implementation and PyTorch Adam.

## Experimental Setup

### Dataset

MNIST handwritten digit classification.

| Property | Value |
|---|---:|
| Training samples | 60,000 |
| Test samples | 10,000 |
| Input dimensions | 28 × 28 |
| Number of classes | 10 |

### Model Architecture

```text
Input (28 × 28)
       │
    Flatten
       │
Linear (784 → 1000)
       │
      ReLU
       │
 Dropout (0.5)
       │
Linear (1000 → 1000)
       │
      ReLU
       │
 Dropout (0.5)
       │
Linear (1000 → 10)
       │
     Output
```

### Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Loss function | Cross-Entropy Loss |
| Batch size | 128 |
| Random seed | 42 |
| Hyperparameter search epochs | 50 |
| Final comparison epochs | 200 |
| Hardware acceleration | CUDA |
| Parameter initialization | PyTorch default |

## Training Pipeline Optimization

The initial implementation used a conventional PyTorch DataLoader-based training pipeline.

To accelerate repeated hyperparameter experiments, the pipeline was optimized by:

- Loading the complete MNIST dataset into GPU memory.
- Performing image normalization once before training.
- Generating shuffled minibatches directly through tensor indexing.
- Accumulating training loss on the GPU.
- Reducing unnecessary CPU-GPU synchronization.
- Removing repeated test-set evaluation during hyperparameter tuning.

| Pipeline | Approximate time per epoch |
|---|---:|
| Initial pipeline | 10.5 seconds |
| Optimized pipeline — custom Adam | 1.0–1.1 seconds |
| Optimized pipeline — built-in optimizers | 0.5–0.7 seconds |

The optimized pipeline substantially reduced the computational cost of hyperparameter exploration. These timings represent different end-to-end workloads rather than an isolated DataLoader benchmark.

## Adam Hyperparameter Analysis

### Learning Rate Sensitivity

Eight learning rates were initially evaluated over 50 epochs.

| Learning rate | Training loss at epoch 50 |
|---:|---:|
| 0.00005 | 0.017601 |
| **0.0001** | **0.008139** |
| 0.0002 | 0.009276 |
| 0.0003 | 0.010168 |
| 0.0005 | 0.015108 |
| 0.0007 | 0.020300 |
| 0.001 | 0.032154 |
| 0.003 | 0.111203 |

Larger learning rates generally provided faster initial convergence but produced higher training losses towards the end of training.

The optimal learning rate also changed depending on the training duration.

### Beta Parameter Sensitivity

A grid search was conducted using:

```python
learning_rates = [0.00005, 0.0001]
beta1_values = [0.8, 0.9, 0.95]
beta2_values = [0.99, 0.999, 0.9999]
```

A total of 18 configurations were evaluated, including two previously completed baseline configurations.

Training loss at epoch 50 for a learning rate of `0.0001`:

| β₁ / β₂ | 0.99 | 0.999 | 0.9999 |
|---|---:|---:|---:|
| 0.8 | 0.007833 | 0.007975 | 0.008985 |
| 0.9 | **0.007581** | 0.008139 | 0.009373 |
| 0.95 | 0.007945 | 0.007923 | 0.009117 |

The results indicated that learning rate had a greater influence on convergence than changes in the tested beta parameters.

### Long-Term Adam Convergence

Selected configurations were extended to 200 epochs.

| Learning rate | β₁ | β₂ | Epoch 200 loss | Final 20-epoch mean |
|---:|---:|---:|---:|---:|
| **0.00005** | **0.9** | **0.999** | **0.001559** | **0.001786** |
| 0.0001 | 0.9 | 0.999 | 0.001894 | 0.002182 |
| 0.0001 | 0.9 | 0.99 | 0.001705 | 0.002000 |
| 0.0002 | 0.9 | 0.999 | 0.003589 | 0.003511 |

Although `0.0001` performed better over shorter training durations, `0.00005` achieved the lowest average training loss towards the end of the 200-epoch experiment.

## Optimizer Comparison

The following optimization algorithms were evaluated:

- Adam
- AdaGrad
- AdaDelta
- RMSProp
- Nesterov Accelerated Gradient

Adam used the custom implementation, while the competing optimizers used PyTorch's built-in implementations.

An additional 39 hyperparameter configurations were evaluated across the four competing optimizers. Promising configurations were subsequently extended to 200 epochs using saved model and optimizer checkpoints.

### Final Hyperparameters

| Optimizer | Learning rate | Additional parameters |
|---|---:|---|
| Adam | 0.00005 | β₁ = 0.9, β₂ = 0.999 |
| AdaGrad | 0.01 | Default |
| AdaDelta | 0.5 | ρ = 0.9 |
| RMSProp | 0.00005 | α = 0.99 |
| Nesterov | 0.03 | Momentum = 0.8 |

### Training Convergence

![Optimizer convergence comparison](results/final_comparison/training_cost.png)

### Final Results

The best configuration for each optimizer was selected using the average training loss over epochs 181–200.

| Optimizer | Epoch 10 | Epoch 50 | Epoch 100 | Epoch 200 | Final 20-epoch mean |
|---|---:|---:|---:|---:|---:|
| **AdaDelta** | 0.046315 | 0.006709 | 0.003013 | 0.001531 | **0.001374** |
| RMSProp | 0.129763 | 0.018246 | 0.004693 | 0.001650 | 0.001674 |
| Adam | 0.135700 | 0.017601 | 0.004722 | 0.001559 | 0.001786 |
| Nesterov | 0.062411 | 0.009472 | 0.004242 | 0.001853 | 0.002030 |
| AdaGrad | 0.044398 | 0.008579 | 0.004292 | 0.002181 | 0.002327 |

## Key Findings

### 1. Hyperparameter selection significantly affects optimizer performance

Adam's 50-epoch training loss decreased by approximately 76% after tuning its learning rate and beta parameters relative to the default configuration in the optimized training pipeline.

Comparisons based exclusively on default hyperparameters may therefore provide an incomplete picture of optimizer performance.

### 2. Optimal hyperparameters depend on training duration

Configurations that performed well over 50 epochs were not necessarily optimal over 200 epochs.

Lower learning rates generally provided more stable long-term convergence in the tested Adam configurations.

### 3. Default beta parameters remain competitive

Despite exploring multiple combinations of β₁ and β₂, Adam's best long-duration configuration retained the original default beta values of 0.9 and 0.999.

### 4. AdaDelta achieved the lowest training loss

Unlike the expected performance ordering motivating this reproduction, AdaDelta achieved the lowest average training loss among the evaluated configurations.

Its final average training loss was approximately 23.1% lower than Adam's.

### 5. Adam and RMSProp exhibited similar convergence

Both optimizers produced closely matching convergence curves under their selected hyperparameter configurations.

### 6. Computational efficiency matters during experimentation

Optimizing data movement, preprocessing, and GPU synchronization substantially reduced training time without modifying the underlying optimization algorithms.

## Limitations

This project is a partial, independent reproduction rather than an exact replication of every experiment in the original paper.

- Experiments were conducted using a single random seed.
- Some architectural and training settings were selected independently.
- Hyperparameter search spaces and budgets differed across optimizers.
- Only selected configurations were extended to 200 epochs.
- The final comparison focuses on training loss rather than test-set generalization.
- No statistical significance analysis across independent runs was performed.
- Other experiments presented in the original paper were outside the scope of this project.

Consequently, the results do not establish that AdaDelta is generally superior to Adam. They describe the behavior observed under this particular experimental setup.

## Reproducibility

The experiments use fixed random seeds, consistent model architectures, and controlled minibatch shuffling.

Checkpoints preserve:

- Model parameters.
- Optimizer states.
- Adam moment estimates and timesteps.
- Random number generator states.
- Dataset shuffling states.
- Completed epoch counts.

Training metrics are exported to CSV files for subsequent analysis and visualization.

## Dependencies

```bash
pip install torch torchvision numpy pandas matplotlib seaborn
```

A CUDA-enabled PyTorch installation is recommended for running the experiments efficiently.

## Conclusion

This project successfully implemented and numerically verified the Adam optimization algorithm and reproduced the MNIST optimizer comparison experiment under an independently defined experimental setup.

While the original optimizer performance ordering was not reproduced, the experiments highlighted the importance of hyperparameter selection, training duration, computational efficiency, and controlled experimental comparisons.

The results reinforce that optimizer effectiveness is dependent on the specific problem and experimental conditions rather than a universally optimal choice.

## References

1. Kingma, D. P., & Ba, J. (2014). *Adam: A Method for Stochastic Optimization*. https://arxiv.org/abs/1412.6980
2. PyTorch Optimizer Documentation. https://docs.pytorch.org/docs/stable/optim.html
3. Ruder, S. (2016). *An Overview of Gradient Descent Optimization Algorithms*. https://arxiv.org/abs/1609.04747