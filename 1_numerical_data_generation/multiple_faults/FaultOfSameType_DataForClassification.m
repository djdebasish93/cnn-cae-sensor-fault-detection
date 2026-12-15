% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
clc; clear; close all

load('DataSet_2Faults.mat')
load('DataSet_3Faults.mat')

SameTypeFault_DataClassification = cat(3, Missing2, Random2, Trend2, Jump2, Missing3, Random3, Trend3, Jump3);

save SameTypeFault_DataClassification.mat SameTypeFault_DataClassification