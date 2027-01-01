# Stepsize modulation for cross entropy

This repository contains implementations for [Stepsize modulation for cross entropy from local quadratic optimization](https://arxiv.org/abs/2611.05191) in PyTorch.

Two algoritms so-dz and cs-dq are presented. Algorithms decrease the loss faster than the schedule that is perturbed and increase monotonicity. Also, test accuracy is improved compared to SGD, LEAP and Lookahead algorithms in some experiments.

## Experiments

Experiments are organised as presets in experiments_serial.py. Experiments are designed to run comparing optimisers with the identically initialised nets and in the same epochs/minibatches cycle. Five optimisers are included for comparison: cs-dq(netline), so-dz(dz), lookahead, leap and sgd. There are 16 presaved weights for ResNet which we use for experiments and the manual seed for PyTorch dataloader is similarly fixed in range 0 - 15. The following experiments are available:

| Experiment Num | Description |
| ---- | --------------------- |
| 101  | RESNET18/CIFAR10      |
| 111  | RESNET18/CIFAR100     |
| 121  | RESNET34/CIFAR10      |
| 131  | RESNET34/CIFAR100     |
| 141  | RESNET18/SVHN         |
| 151  | RESNET18/TinyImageNet |

### How to run experiment
To run the experiment, run the following command in your terminal:

```bash
python experiments_serial.py <experiment_num> <job_number> <epochs_number> <optimisers_mask> <manual_seed>
```

#### Parameters

| Parameter | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `experiment_num` | `number` | **Yes** | *None* | Experiment num from the list above. |
| `job_number` | `string` | No | `0` | String id to use in log-file name as a suffix. |
| `epochs_number` | `number` | No | `50` | Number of epochs in the run. |
| `optimisers_mask` | `number` | No | `31` | Bitmask to select optimisers. The optimisers have the following ids: cs-dq(netline) = 1, so-dz(dz) = 2, lookahead = 4, leap = 8, sgd = 16. The bitmask by bitwise and with the ids excludes the optimisers. For example, optimisers_mask = 15 will exclude sgd. If the bitmask not set, all optimisers are included. |
| `manual_seed` | `number` | No | `-1` | Value from 0 to 15 to use fixed net initialisation and data loader. If not set, seed is not fixed. |

#### Example

Example of command to run experiment 100 with sgd excluded:

```bash
python experiments_pack2.py 100 146 50 15 0
```

#### Analysis of output data
When run, experiments print information to standard output. It is recommended to redirect output to \*.out files in some directory and to use utility log_parser.py to parse information:

```bash
python log_parser.py <target_directory>
```
