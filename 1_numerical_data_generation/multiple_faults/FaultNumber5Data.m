% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
clc; clear; close all

load('DataSet_E_1Faulty.mat')

TrainingAllGood = Normal(:,:,1:1000);

% TrainingAllGood = Normal;


%% Dealing with two bad sensors

highestNumber=size(TrainingAllGood,2); % number of sensor
rows=4; % number of fault types
columns=size(TrainingAllGood,3); % number of training data
nosFault=5;
 TimeSample=size(TrainingAllGood,1);

% highestNumber=10; % number of sensor
% rows=4; % number of fault types
% columns=1000; % number of training data
% nosFault=3;

for i=1:rows
    for j=1:columns
        EightRands=randperm(highestNumber, nosFault);
        ThreeRandsReshape = reshape(EightRands,[1,1,nosFault]);
        randomNumbers(i,j,:)=ThreeRandsReshape;
    end
end

randomNumbersA=randomNumbers(:,:,1);
randomNumbersB=randomNumbers(:,:,2);
randomNumbersC=randomNumbers(:,:,3);
randomNumbersD=randomNumbers(:,:,4);
randomNumbersE=randomNumbers(:,:,5);
% randomNumbersF=randomNumbers(:,:,6);
% randomNumbersG=randomNumbers(:,:,7);
% randomNumbersH=randomNumbers(:,:,8);


%%

AllGood=TrainingAllGood(:, :, 1);

for i=1:columns
    
    %% Fault Type 1: Missing Data
    
    ZeroingOut=TrainingAllGood(:, :, i);
    ZeroingOut(:, randomNumbersA(1,i))=0;
    ZeroingOut(:, randomNumbersB(1,i))=0;
    ZeroingOut(:, randomNumbersC(1,i))=0;
    ZeroingOut(:, randomNumbersD(1,i))=0;
    ZeroingOut(:, randomNumbersE(1,i))=0;
%     ZeroingOut(:, randomNumbersF(1,i))=0;
%     ZeroingOut(:, randomNumbersG(1,i))=0;
%     ZeroingOut(:, randomNumbersH(1,i))=0;
    MissingData(:,:,i)=ZeroingOut;
    
    %% Fault Type 2: Ouliers with sudden jump

    spikyness=ceil(rand*TimeSample);
    RandpermInt=randperm(TimeSample, spikyness);
    SuddenJumps=TrainingAllGood(:, :, i);
    SuddenJumps(RandpermInt, randomNumbersA(2,i))=SuddenJumps(RandpermInt, randomNumbersA(2,i))*rand*10;
    SuddenJumps(RandpermInt, randomNumbersB(2,i))=SuddenJumps(RandpermInt, randomNumbersB(2,i))*rand*10;
    SuddenJumps(RandpermInt, randomNumbersC(2,i))=SuddenJumps(RandpermInt, randomNumbersC(2,i))*rand*10;
    SuddenJumps(RandpermInt, randomNumbersD(2,i))=SuddenJumps(RandpermInt, randomNumbersD(2,i))*rand*10;
    SuddenJumps(RandpermInt, randomNumbersE(2,i))=SuddenJumps(RandpermInt, randomNumbersE(2,i))*rand*10;
%     SuddenJumps(RandpermInt, randomNumbersF(2,i))=SuddenJumps(RandpermInt, randomNumbersF(2,i))*rand*10;
%     SuddenJumps(RandpermInt, randomNumbersG(2,i))=SuddenJumps(RandpermInt, randomNumbersG(2,i))*rand*10;
%     SuddenJumps(RandpermInt, randomNumbersH(2,i))=SuddenJumps(RandpermInt, randomNumbersH(2,i))*rand*10;
    SuddenJumpData(:,:,i)=SuddenJumps;
    


    %% Fault Type 3: Random Noise
    StDev=mean(std(TrainingAllGood(:, :, i)));
    RandomNoise=TrainingAllGood(:, :, i);
    RandomNoise(:, randomNumbersA(3,i))=normrnd(0, StDev, [TimeSample, 1]);
    RandomNoise(:, randomNumbersB(3,i))=normrnd(0, StDev, [TimeSample, 1]);
    RandomNoise(:, randomNumbersC(3,i))=normrnd(0, StDev, [TimeSample, 1]);
    RandomNoise(:, randomNumbersD(3,i))=normrnd(0, StDev, [TimeSample, 1]);
    RandomNoise(:, randomNumbersE(3,i))=normrnd(0, StDev, [TimeSample, 1]);
%     RandomNoise(:, randomNumbersF(3,i))=normrnd(0, StDev, [TimeSample, 1]);
%     RandomNoise(:, randomNumbersG(3,i))=normrnd(0, StDev, [TimeSample, 1]);
%     RandomNoise(:, randomNumbersH(3,i))=normrnd(0, StDev, [TimeSample, 1]);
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
    
    interceptRandom5=rand*2-1;   % the intercept and the slopes will be in between -1 and  1 for sure.
    slopeRandom5=MaxData*(rand*2-1)/TimeSample*10;
    StLine5=interceptRandom5+slopeRandom5*(1:TimeSample)';
    
%     interceptRandom6=rand*2-1;   % the intercept and the slopes will be in between -1 and  1 for sure.
%     slopeRandom6=MaxData*(rand*2-1)/TimeSample*10;
%     StLine6=interceptRandom6+slopeRandom6*(1:TimeSample)';
    
%     interceptRandom7=rand*2-1;   % the intercept and the slopes will be in between -1 and  1 for sure.
%     slopeRandom7=MaxData*(rand*2-1)/TimeSample*10;
%     StLine7=interceptRandom7+slopeRandom7*(1:TimeSample)';
    
%     interceptRandom8=rand*2-1;   % the intercept and the slopes will be in between -1 and  1 for sure.
%     slopeRandom8=MaxData*(rand*2-1)/TimeSample*10;
%     StLine8=interceptRandom8+slopeRandom8*(1:TimeSample)';
    
    
    TrendyNoise=TrainingAllGood(:, :, i);
    TrendyNoise(:, randomNumbersA(4,i))=TrendyNoise(:, randomNumbersA(4,i))+StLine1;
    TrendyNoise(:, randomNumbersB(4,i))=TrendyNoise(:, randomNumbersB(4,i))+StLine2;
    TrendyNoise(:, randomNumbersC(4,i))=TrendyNoise(:, randomNumbersC(4,i))+StLine3;
    TrendyNoise(:, randomNumbersD(4,i))=TrendyNoise(:, randomNumbersD(4,i))+StLine4;
    TrendyNoise(:, randomNumbersE(4,i))=TrendyNoise(:, randomNumbersE(4,i))+StLine5;
%     TrendyNoise(:, randomNumbersF(4,i))=TrendyNoise(:, randomNumbersF(4,i))+StLine6;
%     TrendyNoise(:, randomNumbersG(4,i))=TrendyNoise(:, randomNumbersG(4,i))+StLine7;
%     TrendyNoise(:, randomNumbersH(4,i))=TrendyNoise(:, randomNumbersH(4,i))+StLine8;
    TrendyData(:,:,i)=TrendyNoise;
    
    
    
end


for i=1:10
    figure(1); subplot(4,3,i); plot(AllGood(:,i));
    figure(2); subplot(4,3,i); plot(ZeroingOut(:,i));
    figure(3); subplot(4,3,i); plot(SuddenJumps(:,i));
    figure(4); subplot(4,3,i); plot(RandomNoise(:,i));
    figure(5); subplot(4,3,i); plot(TrendyNoise(:,i));
end

Normal5=TrainingAllGood;
Missing5=MissingData;
Jump5=SuddenJumpData;
Random5=RandomData;
Trend5=TrendyData;
MissingSensorInfor=randomNumbers;


% save DataSet_8Faults_FullData.mat Normal8 Missing8 Jump8 Random8 Trend8 MissingSensorInfor

save DataSet_5Faults.mat Normal5 Missing5 Jump5 Random5 Trend5 MissingSensorInfor







