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
Duration=500;   %Duration=input('Time duration  ');
 
% [ Acc_resp_ambient, Force_WGN ] = Z_AmbientVibration( Nos_dof, Ambient_Force_amp, Mass_global, Stiff_global, Damp_global, Time_Step, Duration );
% [ Acc_resp_ambient, Force_WGN ] = Z_AmbientVibration_B( Nos_dof, Ambient_Force_amp, Mass_global, Stiff_global, Damp_global, Time_Step, Duration );
[ Acc_resp_ambient, Force_WGN ] = Z_AmbientVibration_C( Nos_dof, Ambient_Force_amp, Mass_global, Stiff_global, Damp_global, Time_Step, Duration );

fs=1/Time_Step;
for i=1:Nos_dof
    [freq(:,i),P1(:,i)] = DJ_FFT(Acc_resp_ambient(:,i), fs);
end

% for i=1:Nos_dof
% figure(1); subplot(4,3,i); plot(Acc_resp_ambient(:,i));
% figure(2); subplot(4,3,i); plot(freq(:,i),P1(:,i));
% end

%% Maximum normalization is happening here.

Stdev = std(Acc_resp_ambient(:));
Acc_resp_ambient = Acc_resp_ambient/Stdev;



%%

TrainingAllGood=zeros(1/Time_Step, Nos_dof, Duration);
for i=1:Duration
    TrainingAllGood(:,:,i)=Acc_resp_ambient((i-1)/Time_Step+1:i/Time_Step, :);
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
    
    if (i>0) && (i<101)
        ZeroingOut40 = TrainingAllGood(:, :, i);
        startpt1 = randi(150);
        ZeroingOut40(startpt1:startpt1+40, :) = ZeroingOut(startpt1:startpt1+40, :);
        MissingDataTemp(:,:,i)=ZeroingOut40;
    elseif (i>100) && (i<201)
        ZeroingOut80 = TrainingAllGood(:, :, i);
        startpt1 = randi(110);
        ZeroingOut80(startpt1:startpt1+80, :) = ZeroingOut(startpt1:startpt1+80, :);
        MissingDataTemp(:,:,i)=ZeroingOut80;
    elseif (i>200) && (i<301)
        ZeroingOut120 = TrainingAllGood(:, :, i);
        startpt1 = randi(70);
        ZeroingOut120(startpt1:startpt1+120, :) = ZeroingOut(startpt1:startpt1+120, :);
        MissingDataTemp(:,:,i)=ZeroingOut120;        
    elseif (i>300) && (i<401)
        ZeroingOut160 = TrainingAllGood(:, :, i);
        startpt1 = randi(30);
        ZeroingOut160(startpt1:startpt1+160, :) = ZeroingOut(startpt1:startpt1+160, :);
        MissingDataTemp(:,:,i)=ZeroingOut160;     
    elseif (i>400) && (i<501)
        MissingDataTemp(:,:,i)=ZeroingOut;
    end
    
    %% Fault Type 2: Ouliers with sudden jump

    spikyness=ceil(rand*TimeSample);
    RandpermInt=randperm(TimeSample, spikyness);
    SuddenJumps=TrainingAllGood(:, :, i);
    SuddenJumps(RandpermInt, randomNumbers(2,i))=SuddenJumps(RandpermInt, randomNumbers(2,i))*rand*10;
    
	if (i>0) && (i<101)
        SuddenJumps40 = TrainingAllGood(:, :, i);
        startpt2 = randi(150);
        SuddenJumps40(startpt2:startpt2+40, :) = SuddenJumps(startpt2:startpt2+40, :);
        SuddenJumpDataTemp(:,:,i)=SuddenJumps40;
    elseif (i>100) && (i<201)
        SuddenJumps80 = TrainingAllGood(:, :, i);
        startpt2 = randi(110);
        SuddenJumps80(startpt2:startpt2+80, :) = SuddenJumps(startpt2:startpt2+80, :);
        SuddenJumpDataTemp(:,:,i)=SuddenJumps80;                
    elseif (i>200) && (i<301)
        SuddenJumps120 = TrainingAllGood(:, :, i);
        startpt2 = randi(70);
        SuddenJumps120(startpt2:startpt2+120, :) = SuddenJumps(startpt2:startpt2+120, :);
        SuddenJumpDataTemp(:,:,i)=SuddenJumps120;            
	elseif (i>300) && (i<401)
        SuddenJumps160 = TrainingAllGood(:, :, i);
        startpt2 = randi(30);
        SuddenJumps160(startpt2:startpt2+160, :) = SuddenJumps(startpt2:startpt2+160, :);
        SuddenJumpDataTemp(:,:,i)=SuddenJumps160;        
    elseif (i>400) && (i<501)
        SuddenJumpDataTemp(:,:,i)=SuddenJumps;        
    end
    


    %% Fault Type 3: Random Noise
    StDev=mean(std(TrainingAllGood(:, :, i)));
    RandomNoise=TrainingAllGood(:, :, i);
    RandomNoise(:, randomNumbers(3,i))=normrnd(0, StDev, [TimeSample, 1]);
    
	if (i>0) && (i<101)
        RandomNoise40 = TrainingAllGood(:, :, i);
        startpt3 = randi(150);
        RandomNoise40(startpt3:startpt3+40, :) = RandomNoise(startpt3:startpt3+40, :);
        RandomDataTemp(:,:,i)=RandomNoise40;        
	elseif (i>100) && (i<201)
        RandomNoise80 = TrainingAllGood(:, :, i);
        startpt3 = randi(110);
        RandomNoise80(startpt3:startpt3+80, :) = RandomNoise(startpt3:startpt3+80, :);
        RandomDataTemp(:,:,i)=RandomNoise80;              
    elseif (i>200) && (i<301)
        RandomNoise120 = TrainingAllGood(:, :, i);
        startpt3 = randi(70);
        RandomNoise120(startpt3:startpt3+120, :) = RandomNoise(startpt3:startpt3+120, :);
        RandomDataTemp(:,:,i)=RandomNoise120;          
	elseif (i>300) && (i<401)
        RandomNoise160 = TrainingAllGood(:, :, i);
        startpt3 = randi(30);
        RandomNoise160(startpt3:startpt3+160, :) = RandomNoise(startpt3:startpt3+160, :);
        RandomDataTemp(:,:,i)=RandomNoise160;           
    elseif (i>400) && (i<501)
        RandomDataTemp(:,:,i)=RandomNoise;     
    end


%% Fault Type 4: Trendy Data
    interceptRandom=rand*2-1;   % the intercept and the slopes will be in between -1 and  1 for sure.
    MaxData=mean(max(abs(TrainingAllGood(:, :, i))));
    slopeRandom=MaxData*(rand*2-1)/TimeSample*10;
    StLine=interceptRandom+slopeRandom*(1:TimeSample)';
    TrendyNoise=TrainingAllGood(:, :, i);
    TrendyNoise(:, randomNumbers(4,i))=TrendyNoise(:, randomNumbers(4,i))+StLine;
    
    if (i>0) && (i<101)
        TrendyNoise40 = TrainingAllGood(:, :, i);
        startpt4 = randi(150);
        TrendyNoise40(startpt4:startpt4+40, :) = TrendyNoise(startpt4:startpt4+40, :);
        TrendyDataTemp(:,:,i)=TrendyNoise40;    
	elseif (i>100) && (i<201)
        TrendyNoise80 = TrainingAllGood(:, :, i);
        startpt4 = randi(110);
        TrendyNoise80(startpt4:startpt4+80, :) = TrendyNoise(startpt4:startpt4+80, :);
        TrendyDataTemp(:,:,i)=TrendyNoise80;          
    elseif (i>200) && (i<301)
        TrendyNoise120 = TrainingAllGood(:, :, i);
        startpt4 = randi(70);
        TrendyNoise120(startpt4:startpt4+120, :) = TrendyNoise(startpt4:startpt4+120, :);
        TrendyDataTemp(:,:,i)=TrendyNoise120;                  
	elseif (i>300) && (i<401)
        TrendyNoise160 = TrainingAllGood(:, :, i);
        startpt4 = randi(30);
        TrendyNoise160(startpt4:startpt4+160, :) = TrendyNoise(startpt4:startpt4+160, :);
        TrendyDataTemp(:,:,i)=TrendyNoise160;            
    elseif (i>400) && (i<501)
        TrendyDataTemp(:,:,i)=TrendyNoise;  
    end
    
end


for i=1:10
    figure(1); subplot(4,3,i); plot(AllGood(:,i));
    figure(2); subplot(4,3,i); plot(ZeroingOut40(:,i));
    figure(3); subplot(4,3,i); plot(SuddenJumps40(:,i));
    figure(4); subplot(4,3,i); plot(RandomNoise40(:,i));
    figure(5); subplot(4,3,i); plot(TrendyNoise40(:,i));
end

for i=1:10
    figure(11); subplot(4,3,i); plot(AllGood(:,i));
    figure(12); subplot(4,3,i); plot(ZeroingOut80(:,i));
    figure(13); subplot(4,3,i); plot(SuddenJumps80(:,i));
    figure(14); subplot(4,3,i); plot(RandomNoise80(:,i));
    figure(15); subplot(4,3,i); plot(TrendyNoise80(:,i));
end

for i=1:10
    figure(21); subplot(4,3,i); plot(AllGood(:,i));
    figure(22); subplot(4,3,i); plot(ZeroingOut120(:,i));
    figure(23); subplot(4,3,i); plot(SuddenJumps120(:,i));
    figure(24); subplot(4,3,i); plot(RandomNoise120(:,i));
    figure(25); subplot(4,3,i); plot(TrendyNoise120(:,i));
end

for i=1:10
    figure(31); subplot(4,3,i); plot(AllGood(:,i));
    figure(32); subplot(4,3,i); plot(ZeroingOut160(:,i));
    figure(33); subplot(4,3,i); plot(SuddenJumps160(:,i));
    figure(34); subplot(4,3,i); plot(RandomNoise160(:,i));
    figure(35); subplot(4,3,i); plot(TrendyNoise160(:,i));
end

for i=1:10
    figure(41); subplot(4,3,i); plot(AllGood(:,i));
    figure(42); subplot(4,3,i); plot(ZeroingOut(:,i));
    figure(43); subplot(4,3,i); plot(SuddenJumps(:,i));
    figure(44); subplot(4,3,i); plot(RandomNoise(:,i));
    figure(45); subplot(4,3,i); plot(TrendyNoise(:,i));
end

Normal = TrainingAllGood;
Missing=MissingDataTemp;
Jump=SuddenJumpDataTemp;
Random=RandomDataTemp;
Trend=TrendyDataTemp;
MissingSensorInfor=randomNumbers;

save TempFaultyDataSet.mat Normal Missing Jump Random Trend MissingSensorInfor Stdev

