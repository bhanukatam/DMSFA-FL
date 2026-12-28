# DMSFA-FL

## Dynamic Minimum-Sufficient Feature Allocation
## for Federated Learning

A research framework for resource-aware and risk-aware
federated intrusion detection in heterogeneous IoT networks.

## Research Objectives

- Maintain effective intrusion detection quality.
- Reduce unnecessary feature utilization.
- Adapt feature allocation to client resource constraints.
- Support risk-aware feature selection.
- Investigate computational and communication efficiency.
- Preserve decentralized training through federated learning.

## Proposed Framework

DMSFA-FL investigates client-specific feature allocation
instead of requiring every IoT client to use all features.

The framework combines dynamic feature selection,
local neural network training, resource-aware constraints,
risk-aware quality targets and federated aggregation.

## Experimental Evaluation

| Experiment | Research objective |
|---|---|
| E01 | Intrusion detection performance |
| E02 | Feature selection comparison |
| E03 | Minimum sufficient feature allocation |
| E04 | Resource-aware allocation |
| E05 | Risk-aware allocation |
| E06 | Dynamic resource adaptation |
| E07 | Binary and multiclass detection |
| E08 | IID and non-IID data distributions |
| E09 | Aggregation comparison |
| E10 | Scalability |
| E11 | Computational overhead |
| E12 | Component ablation |

## Datasets

- CICIoT2023
- Edge-IIoTset
- Gotham 2025

Raw datasets are not distributed in this repository.

See Datasets/README.md for dataset sources.

## Repository Structure

    DMSFA-FL/
    |-- Experiments/
    |   |-- Experiment_01/
    |   |-- ...
    |   |-- Experiment_12/
    |-- Shared_Code/
    |-- Baselines/
    |-- Datasets/
    |-- Documentation/
    |-- Verification/
    |-- README.md

Each experiment contains source code, graphs and results.

## Technologies

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Federated Learning

## Research Integrity

Experimental versions are retained separately where possible.
Results must be interpreted according to their respective
protocols, datasets, seeds and evaluation splits.

Resource estimates and simulated constraints should not
be interpreted as physical IoT hardware measurements.

Not all experimental quality targets were achieved.

## Verification Status

All 110 Python source files passed the syntax audit at
the initial release preparation stage.

Syntax verification does not establish runtime correctness
or complete experimental reproducibility.

Some scripts require external datasets, trained checkpoints,
original directory structures and additional dependencies.

## Project Status

Academic research repository under preparation.
Scientific validation and publication review are ongoing.

## Author

Bhanu Katam and Project Team

