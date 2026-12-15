% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
clc; clear; close all

% For simplicity it is assumed that all the DOFs has same Mass and Stiffness
Nos_dof=10;           %no of dof
MassEle=100;  % in Kg 
StiffEle=10^6; % in N/m

Mass=MassEle*ones(1, Nos_dof);
Stiffness=StiffEle*ones(1, Nos_dof);
Damping_ratio=0.01;

[ Mass_global, Stiff_global, Damp_global, Exactphi, Omega_Hz, Normalized_Phi] = M_ShearAssembly(Nos_dof, Mass, Stiffness, Damping_ratio);

% [Omega_Hz = 2.3787, 7.0831, 11.6292, 15.9155,  19.8463, 23.3338, 26.3000,
% 28.6787, 30.4168, 31.4755]

% ambient force amplitude in N
Ambient_Force_amp=10*ones(1,Nos_dof);       % equal force in all dof
Time_Step=0.005;           % dt=input('Time step  ');   % sampling frequency 200 Hz          
Duration=10000;   %Duration=input('Time duration  ');
 

[ Disp_resp_ambient, Force_WGN, Ycal,Xcal ] = Z_AmbientVibration_C_Disp( Nos_dof, Ambient_Force_amp, Mass_global, Stiff_global, Damp_global, Time_Step, Duration );


% DD = Xcal(:,1:Nos_dof);
% VV1 = Xcal(:,1+Nos_dof:2*Nos_dof);
% VV2 = Ycal(:,1:Nos_dof);
% AA = Ycal(:,1+Nos_dof:2*Nos_dof);
% 
% norm(VV1-VV2)
% 
% return

fs=1/Time_Step;
for i=1:Nos_dof
    [freq(:,i),P1(:,i)] = DJ_FFT(Disp_resp_ambient(:,i), fs);
end

for i=1:Nos_dof
figure(1); subplot(4,3,i); plot(Disp_resp_ambient(:,i));
figure(2); subplot(4,3,i); plot(freq(:,i),P1(:,i));
end

%% Maximum normalization is happening here.

% Stdev = std(Acc_resp_ambient(:));
% Acc_resp_ambient = Acc_resp_ambient/Stdev;

tic

data_mean =mean(Disp_resp_ambient);
data_std =std(Disp_resp_ambient);
Disp_resp_ambient = (Disp_resp_ambient-data_mean)./data_std;

toc

% return

%%

TrainingAllGood=zeros(1/Time_Step, Nos_dof, Duration);
for i=1:Duration
    TrainingAllGood(:,:,i)=Disp_resp_ambient((i-1)/Time_Step+1:i/Time_Step, :);
end

% save TrainingAllGood.mat TrainingAllGood

% define axis of TrainingAllGood (one row indicates 10 sensors, one column
% indicates the time history, z indicates the number of training sample)
% hence the dimension is 1000*10*100


%%

%% First Dealing with only one bad sensor

highestNumber=size(TrainingAllGood,2); % number of sensor
rows=4; % number of fault types
columns=size(TrainingAllGood,3); % number of training data
randomNumbers = randi(highestNumber, rows, columns);
TimeSample=size(TrainingAllGood,1);

AllGood=TrainingAllGood(:, :, 1);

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


for i=1:10
    figure(1); subplot(4,3,i); plot(AllGood(:,i));
    figure(2); subplot(4,3,i); plot(ZeroingOut(:,i));
    figure(3); subplot(4,3,i); plot(SuddenJumps(:,i));
    figure(4); subplot(4,3,i); plot(RandomNoise(:,i));
    figure(5); subplot(4,3,i); plot(TrendyNoise(:,i));
end



Normal=TrainingAllGood;
Missing1=MissingData;
Jump1=SuddenJumpData;
Random1=RandomData;
Trend1=TrendyData;
MissingSensorInfor=randomNumbers;

return

% save DataSet_A.mat Normal Missing Jump Random Trend MissingSensorInfor 

% save DataSet_B.mat Normal Missing Jump Random Trend MissingSensorInfor Stdev

% save DataSet_C.mat Normal Missing Jump Random Trend MissingSensorInfor Stdev

save DataSet_Disp_E_1Faulty.mat Normal Missing1 Jump1 Random1 Trend1 MissingSensorInfor data_mean data_std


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

save DataDispForClassification.mat Training_X Training_Y Testing_X Testing_Y NormalClassNo MissingClassNo RandomClassNo TrendClassNo JumpClassNo




