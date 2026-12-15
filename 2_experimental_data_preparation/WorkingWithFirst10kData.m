% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
clc; clear; close all

load TrainingAllGoodFirst10000.mat

TrainingAllGood = TrainingAllGoodFirst10000;

clearvars -except TrainingAllGood


%% First Dealing with only one bad sensor

highestNumber=size(TrainingAllGood,2); % number of sensor
rows=4; % number of fault types
columns=size(TrainingAllGood,3); % number of training data
randomNumbers = randi(highestNumber, rows, columns);
TimeSample=size(TrainingAllGood,1);

AllGood=TrainingAllGood(:, :, end);

for i=1:columns
    
    %% Fault Type 1: Missing Data
    
    ZeroingOut=TrainingAllGood(:, :, i);
    ZeroingOut(:, randomNumbers(1,i))=0;
    MissingData(:,:,i)=ZeroingOut;
    
    %% Fault Type 2: Ouliers with sudden jump

    spikyness=ceil(rand*TimeSample);
    RandpermInt=randperm(TimeSample, spikyness);
    SuddenJumps=TrainingAllGood(:, :, i);
    SuddenJumps(RandpermInt, randomNumbers(2,i))=SuddenJumps(RandpermInt, randomNumbers(2,i))*rand*10;
    SuddenJumpData(:,:,i)=SuddenJumps;
    


%% Fault Type 3: Random Noise
StDev=mean(std(TrainingAllGood(:, :, i)));
RandomNoise=TrainingAllGood(:, :, i);
RandomNoise(:, randomNumbers(3,i))=normrnd(0, StDev, [TimeSample, 1]);
RandomData(:,:,i)=RandomNoise;


%% Fault Type 4: Trendy Data
    interceptRandom=rand*2-1;   % the intercept and the slopes will be in between -1 and  1 for sure.
    MaxData=mean(max(abs(TrainingAllGood(:, :, i))));
    slopeRandom=MaxData*(rand*2-1)/TimeSample*10;
    StLine=interceptRandom+slopeRandom*(1:TimeSample)';
    TrendyNoise=TrainingAllGood(:, :, i);
    TrendyNoise(:, randomNumbers(4,i))=TrendyNoise(:, randomNumbers(4,i))+StLine;
    TrendyData(:,:,i)=TrendyNoise;
    
    
    
end


for i=1:8
    figure(101); subplot(3,3,i); plot(AllGood(:,i));
    figure(102); subplot(3,3,i); plot(ZeroingOut(:,i));
    figure(103); subplot(3,3,i); plot(SuddenJumps(:,i));
    figure(104); subplot(3,3,i); plot(RandomNoise(:,i));
    figure(105); subplot(3,3,i); plot(TrendyNoise(:,i));
end

% for i=1:8
%     figure(101); subplot(3,3,i); plot(Normal(:,i,1));
%     figure(102); subplot(3,3,i); plot(Missing(:,i,1));
%     figure(103); subplot(3,3,i); plot(Jump(:,i,1));
%     figure(104); subplot(3,3,i); plot(Random(:,i,1));
%     figure(105); subplot(3,3,i); plot(Trend(:,i,1));
% end



Normal=TrainingAllGood;
Missing=MissingData;
Jump=SuddenJumpData;
Random=RandomData;
Trend=TrendyData;
MissingSensorInfor=randomNumbers;

dt = 0.00488;
ButterOrder = 6;
ButterBand = [3 200];

save ExptDataForDLTrain_4Mar_Ultimate.mat Normal Missing Jump Random Trend MissingSensorInfor dt ButterOrder ButterBand
