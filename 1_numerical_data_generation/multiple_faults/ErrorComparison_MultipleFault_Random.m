% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
%% Here the training is done using one fault scenario, and testing is being done on the multi fault cases

clc; clear; close all

%% This code is only for the missing data comparison

% FaultType = 1; % 1 means missing
% FaultType = 2; % 2 means outliers/jump
FaultType = 3; % 3 means random
% FaultType = 4; % 4 means trend


%% addressing one fault

load('DataSet_E_1Faulty.mat')
FaultSensorInfo_1_pre = MissingSensorInfor(FaultType, :, :);
FaultSensorInfo_1_pre2 = squeeze(FaultSensorInfo_1_pre);
FaultSensorInfo_1 = FaultSensorInfo_1_pre2(8001:9000)';
Normal1 = Normal(:,:,8001:9000);

Random1_pre = Random1(:,:,8001:9000);

clearvars MissingSensorInfor

%% first addressing two fault

load('DataSet_2Faults.mat')
FaultSensorInfo_2_pre = MissingSensorInfor(FaultType, :, :);
FaultSensorInfo_2 = squeeze(FaultSensorInfo_2_pre);
clearvars MissingSensorInfor

load('DataSet_3Faults.mat')
FaultSensorInfo_3_pre = MissingSensorInfor(FaultType, :, :);
FaultSensorInfo_3 = squeeze(FaultSensorInfo_3_pre);
clearvars MissingSensorInfor

% load('DataSet_4Faults.mat')
% FaultSensorInfo_4_pre = MissingSensorInfor(FaultType, :, :);
% FaultSensorInfo_4 = squeeze(FaultSensorInfo_4_pre);
% clearvars MissingSensorInfor

load('DataSet_4Faults_FullData.mat')
FaultSensorInfo_4_pre = MissingSensorInfor(FaultType, :, :);
FaultSensorInfo_4 = squeeze(FaultSensorInfo_4_pre);
clearvars MissingSensorInfor

load('DataSet_5Faults.mat')
FaultSensorInfo_5_pre = MissingSensorInfor(FaultType, :, :);
FaultSensorInfo_5 = squeeze(FaultSensorInfo_5_pre);
clearvars MissingSensorInfor


load('MultipleFaultyRecon_Random_normalized.mat')

clearvars -except Normal1 Normal2 Normal3 Normal4 Normal5 ...
    Missing1 Missing2 Missing3 Missing4 Missing5... 
    FaultSensorInfo_1 FaultSensorInfo_2 FaultSensorInfo_3 FaultSensorInfo_4 FaultSensorInfo_5...
    test_X_single_fault test_X_double_fault test_X_triple_fault test_X_quadraple_fault test_X_fiftuple_fault