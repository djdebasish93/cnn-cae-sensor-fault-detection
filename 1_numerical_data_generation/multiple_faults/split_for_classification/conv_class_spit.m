% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
clc; clear; close all

load('DataSet_E_1Faulty.mat')

Normal_Train = Normal(:, :, 1:8000);
Normal_Test = Normal(:, :, 8001:end);

Missing_Train = Missing1(:, :, 1:8000);
Missing_Test = Missing1(:, :, 8001:end);

Random_Train = Random1(:, :, 1:8000);
Random_Test = Random1(:, :, 8001:end);

Trend_Train = Trend1(:, :, 1:8000);
Trend_Test = Trend1(:, :, 8001:end);

Jump_Train = Jump1(:, :, 1:8000);
Jump_Test = Jump1(:, :, 8001:end);

num_classes = 5;

Training_X = cat(3, Normal_Train, Missing_Train, Random_Train, Trend_Train, Jump_Train);
Training_Y_pre = [ones(8000, 1); 2*ones(8000, 1); 3*ones(8000, 1); 4*ones(8000, 1); 5*ones(8000, 1)];
Training_Y = full(ind2vec(Training_Y_pre', num_classes));

Testing_X = cat(3, Normal_Test, Missing_Test, Random_Test, Trend_Test, Jump_Test);
Testing_Y_pre = [ones(2000, 1); 2*ones(2000, 1); 3*ones(2000, 1); 4*ones(2000, 1); 5*ones(2000, 1)];
Testing_Y = full(ind2vec(Testing_Y_pre', num_classes));

NormalClassNo = [1; 0; 0; 0; 0];
MissingClassNo = [0; 1; 0; 0; 0];
RandomClassNo = [0; 0; 1; 0; 0];
TrendClassNo = [0; 0; 0; 1; 0];
JumpClassNo = [0; 0; 0; 0; 1];


save DataForClassification.mat Training_X Training_Y Testing_X Testing_Y NormalClassNo MissingClassNo RandomClassNo TrendClassNo JumpClassNo







