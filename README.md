# CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction

Code for the paper published in *Mechanical Systems and Signal Processing* (2022).
**DOI:** [https://doi.org/10.1016/j.ymssp.2021.108723](https://doi.org/10.1016/j.ymssp.2021.108723)

> ## 📌 Please cite this work
> **If you use this code, in whole or in part, please cite the paper below.**
> Citing it is how the authors get credit for making the code freely available.
>
> Jana, D., Patil, J., Herkal, S., Nagarajaiah, S., & Duenas-Osorio, L. (2022). CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction. *Mechanical Systems and Signal Processing*, 169, 108723. https://doi.org/10.1016/j.ymssp.2021.108723

```bibtex
@article{jana2022cnn,
  title   = {CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction},
  author  = {Jana, Debasish and Patil, Jayant and Herkal, Sudheendra and Nagarajaiah, Satish and Duenas-Osorio, Leonardo},
  journal = {Mechanical Systems and Signal Processing},
  volume  = {169},
  pages   = {108723},
  year    = {2022},
  doi     = {10.1016/j.ymssp.2021.108723}
}
```

GitHub's **"Cite this repository"** button (right sidebar) gives the same citation in APA and BibTeX formats.

## Overview

A deep-learning framework that detects, classifies, localizes and corrects **sensor faults** in structural monitoring data:

- a **convolutional neural network (CNN)** detects whether a fault is present and identifies its type (loss of data, random noise, bias/jump, drift/trend) and the faulty sensor;
- a suite of **convolutional autoencoders (CAE)**, one trained for each fault type, reconstructs the correct sensor data;
- the framework is demonstrated for single and multiple sensor faults on simulated data from a shear-type structure and on measured data from a laboratory model of a simplified arch bridge, and compared with recurrent-network and support-vector-regression baselines.

## Repository structure

| Folder | What it contains | Language |
|---|---|---|
| `1_numerical_data_generation/` | Shear-building model, ambient-vibration simulation, and generation of single- and multiple-fault datasets | MATLAB |
| `2_experimental_data_preparation/` | Pre-processing of the laboratory measurements for training | MATLAB |
| `3_deep_learning/numerical_final/` | Final CNN classifier and CAE reconstruction networks (one per fault type) for the numerical data | Python (Keras / TensorFlow) |
| `3_deep_learning/experimental_final/` | Final CNN classifier and CAE reconstruction networks (one per fault type) for the experimental data | Python (Keras / TensorFlow) |
| `4_results_and_plots/` | Error metrics, fault localization, and the figures for numerical and experimental results | MATLAB |
| `5_additional_studies/` | Ablation, displacement-data and misclassification studies added during peer review | MATLAB |
| `6_baseline_comparison/` | Bidirectional RNN, simple RNN and SVR baselines | Python |

## Requirements

- MATLAB (Signal Processing Toolbox) for data generation and post-processing
- Python 3 with `tensorflow`/`keras`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`

The code was written in 2019–2020 with TensorFlow 2.x and standalone Keras; newer versions may need small changes (for example `from tensorflow import keras`, and `Adam` instead of `adam`).

## Data

Datasets (`.mat` files) are **not** stored in this repository because of their size. They are archived on Zenodo:

> **Dataset DOI: [10.5281/zenodo.25263760](https://doi.org/10.5281/zenodo.25263760)**: numerical multi-fault datasets (single, multiple and combined fault types, with missing data) and the experimental validation data used in the paper.

Download the `.mat` files from Zenodo and place them where the scripts expect them (file names on Zenodo are `<original folder>__<file name>.mat`). The numerical data can also be regenerated with the scripts in `1_numerical_data_generation/`. If you use the data, please cite both the paper and the dataset.

Scripts load data by file name (for example `DataSet_C.mat`), so place the `.mat` files in the folder you run the script from.

## Third-party code

None. All code in this repository was written by the authors.

## Notes

This is research code released as it was used for the paper. It has been organized, but not rewritten.

- Each fault type (Jump, Missing, Random, Trend) has its own network script with its own tuned hyper-parameters (epochs, activation, learning rate), as reported in the paper.
- The baseline scripts in `6_baseline_comparison/` read `DataSet_2D.mat`, a two-dimensional (time × sensor) version of the simulated data.
- The plotting scripts in `4_results_and_plots/` read the network outputs under the names used in the paper workflow (for example `SingleFaultRecon_Jump1.mat`, `Classifier.mat`); rename the `.mat` file written by the corresponding script in `3_deep_learning/` accordingly.

### Known gap
- The multiple-fault reconstructions read by `1_numerical_data_generation/multiple_faults/ErrorComparison_MultipleFault*.m` (`MultipleFaultyRecon_*_normalized.mat`) were produced by separate network scripts for 2–8 faulty sensors that were not found in the authors' archive.

## License

Released under the [MIT License](LICENSE). **If you use this code, please cite the paper above.**

## Contact

Debasish Jana: debasish.jana@colostate.edu
