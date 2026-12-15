% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
clc; clear; close all

load('DataSet_E_1Faulty.mat')

% TrainingAllGood = Normal(:,:,1:1000);

TrainingAllGood = Normal;


%% Dealing with two bad sensors

highestNumber=size(TrainingAllGood,2); % number of sensor
rows=4; % number of fault types
columns=size(TrainingAllGood,3); % number of training data
nosFault=4;
 TimeSample=size(TrainingAllGood,1);

% highestNumber=10; % number of sensor
% rows=4; % number of fault types
% columns=1000; % number of training data
% nosFault=3;

for i=1:rows
    for j=1:columns
        ThreeRands=randperm(highestNumber, nosFault);
        ThreeRandsReshape = reshape(ThreeRands,[1,1,nosFault]);
        randomNumbers(i,j,:)=ThreeRandsReshape;
    end
end

randomNumbersA=randomNumbers(:,:,1);
randomNumbersB=randomNumbers(:,:,2);
randomNumbersC=randomNumbers(:,:,3);
randomNumbersD=randomNumbers(:,:,4);


%%

AllGood=TrainingAllGood(:, :, 1);

for i=1:columns
    
    %% Fault Type 1: Missing Data
    
    ZeroingOut=TrainingAllGood(:, :, i);
    ZeroingOut(:, randomNumbersA(1,i))=0;
    ZeroingOut(:, randomNumbersB(1,i))=0;
    ZeroingOut(:, randomNumbersC(1,i))=0;
    ZeroingOut(:, randomNumbersD(1,i))=0;
    MissingData(:,:,i)=ZeroingOut;
    
    %% Fault Type 2: Ouliers with sudden jump

    spikyness=ceil(rand*TimeSample);
    RandpermInt=randperm(TimeSample, spikyness);
    SuddenJumps=TrainingAllGood(:, :, i);
    SuddenJumps(RandpermInt, randomNumbersA(2,i))=SuddenJumps(RandpermInt, randomNumbersA(2,i))*rand*10;
    SuddenJumps(RandpermInt, randomNumbersB(2,i))=SuddenJumps(RandpermInt, randomNumbersB(2,i))*rand*10;
    SuddenJumps(RandpermInt, randomNumbersC(2,i))=SuddenJumps(RandpermInt, randomNumbersC(2,i))*rand*10;
    SuddenJumps(RandpermInt, randomNumbersD(2,i))=SuddenJumps(RandpermInt, randomNumbersD(2,i))*rand*10;
    SuddenJumpData(:,:,i)=SuddenJumps;
    


    %% Fault Type 3: Random Noise
    StDev=mean(std(TrainingAllGood(:, :, i)));
    RandomNoise=TrainingAllGood(:, :, i);
    RandomNoise(:, randomNumbersA(3,i))=normrnd(0, StDev, [TimeSample, 1]);
    RandomNoise(:, randomNumbersB(3,i))=normrnd(0, StDev, [TimeSample, 1]);
    RandomNoise(:, randomNumbersC(3,i))=normrnd(0, StDev, [TimeSample, 1]);
    RandomNoise(:, randomNumbersD(3,i))=normrnd(0, StDev, [TimeSample, 1]);
    RandomData(:,:,i)=RandomNoise;


%% Fault Type 4: Trendy Data
    
    MaxData=mean(max(abs(TrainingAllGood(:, :, i))));
    
    interceptRandom1=rand*2-1;   % the intercept and the slopes will be in between -1 and  1 for sure.
    slopeRandom1=MaxData*(rand*2-1)/TimeSample*10;
    StLine1=interceptRandom1+slopeRandom1*(1:TimeSample)';
    
    interceptRandom2=rand*2-1;   % the intercept and the slopes will be in between -1 and  1 for sure.
    slopeRandom2=MaxData*(rand*2-1)/TimeSample*10;
    StLine2=interceptRandom2+slopeRandom2*(1:TimeSample)';
    
    interceptRandom3=rand*2-1;   % the intercept and the slopes will be in between -1 and  1 for sure.
    slopeRandom3=MaxData*(rand*2-1)/TimeSample*10;
    StLine3=interceptRandom3+slopeRandom3*(1:TimeSample)';
    
    interceptRandom4=rand*2-1;   % the intercept and the slopes will be in between -1 and  1 for sure.
    slopeRandom4=MaxData*(rand*2-1)/TimeSample*10;
    StLine4=interceptRandom4+slopeRandom4*(1:TimeSample)';
    
    
    TrendyNoise=TrainingAllGood(:, :, i);
    TrendyNoise(:, randomNumbersA(4,i))=TrendyNoise(:, randomNumbersA(4,i))+StLine1;
    TrendyNoise(:, randomNumbersB(4,i))=TrendyNoise(:, randomNumbersB(4,i))+StLine2;
    TrendyNoise(:, randomNumbersC(4,i))=TrendyNoise(:, randomNumbersC(4,i))+StLine3;
    TrendyNoise(:, randomNumbersD(4,i))=TrendyNoise(:, randomNumbersD(4,i))+StLine4;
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

Normal4=TrainingAllGood;
Missing4=MissingData;
Jump4=SuddenJumpData;
Random4=RandomData;
Trend4=TrendyData;
MissingSensorInfor=randomNumbers;


save DataSet_4Faults_FullData.mat Normal4 Missing4 Jump4 Random4 Trend4 MissingSensorInfor