% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
clc; clear; close all

load('DataSet_E_1Faulty.mat')

TrainingAllGood = Normal(:,:,1:1000);

%% Dealing with two bad sensors

highestNumber=size(TrainingAllGood,2); % number of sensor
rows=4; % number of fault types
columns=size(TrainingAllGood,3); % number of training data
nosFault=2;
 TimeSample=size(TrainingAllGood,1);

% highestNumber=10; % number of sensor
% rows=4; % number of fault types
% columns=1000; % number of training data
% nosFault=2;

for i=1:rows
    for j=1:columns
        TwoRands=randperm(highestNumber, nosFault);
        TwoRandsReshape = reshape(TwoRands,[1,1,nosFault]);
        randomNumbers(i,j,:)=TwoRandsReshape;
    end
end

randomNumbersA=randomNumbers(:,:,1);
randomNumbersB=randomNumbers(:,:,2);


%%

AllGood=TrainingAllGood(:, :, 1);

for i=1:columns
    
    %% Fault Type 1: Missing Data
    
    ZeroingOut=TrainingAllGood(:, :, i);
    ZeroingOut(:, randomNumbersA(1,i))=0;
    ZeroingOut(:, randomNumbersB(1,i))=0;
    MissingData(:,:,i)=ZeroingOut;
    
    %% Fault Type 2: Ouliers with sudden jump

    spikyness=ceil(rand*TimeSample);
    RandpermInt=randperm(TimeSample, spikyness);
    SuddenJumps=TrainingAllGood(:, :, i);
    SuddenJumps(RandpermInt, randomNumbersA(2,i))=SuddenJumps(RandpermInt, randomNumbersA(2,i))*rand*10;
    SuddenJumps(RandpermInt, randomNumbersB(2,i))=SuddenJumps(RandpermInt, randomNumbersB(2,i))*rand*10;
    SuddenJumpData(:,:,i)=SuddenJumps;
    


    %% Fault Type 3: Random Noise
    StDev=mean(std(TrainingAllGood(:, :, i)));
    RandomNoise=TrainingAllGood(:, :, i);
    RandomNoise(:, randomNumbersA(3,i))=normrnd(0, StDev, [TimeSample, 1]);
    RandomNoise(:, randomNumbersB(3,i))=normrnd(0, StDev, [TimeSample, 1]);
    RandomData(:,:,i)=RandomNoise;


%% Fault Type 4: Trendy Data
    interceptRandom=rand*2-1;   % the intercept and the slopes will be in between -1 and  1 for sure.
    MaxData=mean(max(abs(TrainingAllGood(:, :, i))));
    slopeRandom=MaxData*(rand*2-1)/TimeSample*10;
    StLine=interceptRandom+slopeRandom*(1:TimeSample)';
    TrendyNoise=TrainingAllGood(:, :, i);
    TrendyNoise(:, randomNumbersA(4,i))=TrendyNoise(:, randomNumbersA(4,i))+StLine;
    TrendyNoise(:, randomNumbersB(4,i))=TrendyNoise(:, randomNumbersB(4,i))+StLine;
    TrendyData(:,:,i)=TrendyNoise;
    
    
    
end


for i=1:10
    figure(1); subplot(4,3,i); plot(AllGood(:,i));
    figure(2); subplot(4,3,i); plot(ZeroingOut(:,i));
    figure(3); subplot(4,3,i); plot(SuddenJumps(:,i));
    figure(4); subplot(4,3,i); plot(RandomNoise(:,i));
    figure(5); subplot(4,3,i); plot(TrendyNoise(:,i));
end



% DataSet.Normal=TrainingAllGood;
% DataSet.Missing=MissingData;
% DataSet.Jump=SuddenJumpData;
% DataSet.Random=RandomData;
% DataSet.Trend=TrendyData;
% DataSet.MissingSensorInfor=randomNumbers;

Normal2=TrainingAllGood;
Missing2=MissingData;
Jump2=SuddenJumpData;
Random2=RandomData;
Trend2=TrendyData;
MissingSensorInfor=randomNumbers;


save DataSet_2Faults.mat Normal2 Missing2 Jump2 Random2 Trend2 MissingSensorInfor