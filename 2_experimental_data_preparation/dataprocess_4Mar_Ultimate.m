% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
% In this case the data were bandpass filtered by [3 200] Hz butterworth



clc; clear ; close all

load ExptData_Mar4.mat

dt = 0.000488;

% dt = 0.0005;

fs=1/dt;

% %% Frequency content determination
% for i=1:9
%     [freq(:,i), Power(:,i)] = DJ_FFT(M(:,i), fs);
% end
% 
% %% Plotting purposes
% figure
% for i=1:9
%     subplot(3,3,i)
%     plot(M(:,i)); 
% %     xlim([0 800])
% end
% 
% figure
% for i=1:9
%     subplot(3,3,i)
%     plot(freq(:,i), Power(:,i));
% %     xlim([0 200])
% end

%% Butterworth Filtering to ensure that there is no losses or aliasing


% M1=detrend(M,1);
% 
% for i=1:9
%     [freq1(:,i), Power1(:,i)] = DJ_FFT(M1(:,i), fs);
% end
% 
% figure
% for i=1:9
%     subplot(3,3,i)
%     plot(M1(:,i)); 
% %     xlim([0 800])
% end
% 
% figure
% for i=1:9
%     subplot(3,3,i)
%     plot(freq1(:,i), Power1(:,i));
% %     xlim([0 200])
% end



%%
% fc=200;
% [b,a] = butter(6, fc/(fs/2));

% fc=[3 200];
% [b,a] = butter(6, fc/(fs/2), 'bandpass');
% M_new=filtfilt(b, a, M);
% M_new=filter(b, a, M);

fc=[3 200];
b=fir1(2000, fc/(fs/2), 'bandpass');
a=1;
M_new=filtfilt(b, a, M);

figure
for i=1:9
    subplot(3,3,i)
    plot(M_new(:,i)); 
%     xlim([0 800])
end
% 
% for i=1:9
% [freq_new(:,i), Power_new(:,i)] = DJ_FFT(M_new(:,i), fs);
% end
% 
% figure
% for i=1:9
%     subplot(3,3,i)
%     plot(freq_new(:,i), Power_new(:,i));
% %     xlim([0 200])
% end


% %% Also to skip the desampling and all we can try to do 'decimate' to decrease the sample rate

% % we are doing downsample by 4
% M_low=downsample(M_new, 4);
% 
% for i=1:9
% [freq_low(:,i), Power_low(:,i)] = DJ_FFT(M_low(:,i), fs/4);
% end
% 
% figure
% for i=1:9
%     subplot(3,3,i)
%     plot(M_low(:,i)); 
% %     xlim([0 800])
% end
% 
% figure
% for i=1:9
%     subplot(3,3,i)
%     plot(freq_low(:,i), Power_low(:,i));
% %     xlim([0 200])
% end

%%

Acc_resp_ambient_pre=M_new(30001:end, 1:8);

MaxValNormalize = max(abs(Acc_resp_ambient_pre(:)));
Acc_resp_ambient = Acc_resp_ambient_pre/MaxValNormalize;

[r,c] = size(Acc_resp_ambient);
Batch  = 200;
TrainingAllGood   = permute(reshape(Acc_resp_ambient',[c,Batch,r/Batch]),[2,1,3]);





% %% First Dealing with only one bad sensor
% 
% highestNumber=size(TrainingAllGood,2); % number of sensor
% rows=4; % number of fault types
% columns=size(TrainingAllGood,3); % number of training data
% randomNumbers = randi(highestNumber, rows, columns);
% TimeSample=size(TrainingAllGood,1);
% 
% AllGood=TrainingAllGood(:, :, end);
% 
% for i=1:columns
%     
%     %% Fault Type 1: Missing Data
%     
%     ZeroingOut=TrainingAllGood(:, :, i);
%     ZeroingOut(:, randomNumbers(1,i))=0;
%     MissingData(:,:,i)=ZeroingOut;
%     
%     %% Fault Type 2: Ouliers with sudden jump
% 
%     spikyness=ceil(rand*TimeSample);
%     RandpermInt=randperm(TimeSample, spikyness);
%     SuddenJumps=TrainingAllGood(:, :, i);
%     SuddenJumps(RandpermInt, randomNumbers(2,i))=SuddenJumps(RandpermInt, randomNumbers(2,i))*rand*10;
%     SuddenJumpData(:,:,i)=SuddenJumps;
%     
% 
% 
% %% Fault Type 3: Random Noise
% StDev=mean(std(TrainingAllGood(:, :, i)));
% RandomNoise=TrainingAllGood(:, :, i);
% RandomNoise(:, randomNumbers(3,i))=normrnd(0, StDev, [TimeSample, 1]);
% RandomData(:,:,i)=RandomNoise;
% 
% 
% %% Fault Type 4: Trendy Data
%     interceptRandom=rand*2-1;   % the intercept and the slopes will be in between -1 and  1 for sure.
%     MaxData=mean(max(abs(TrainingAllGood(:, :, i))));
%     slopeRandom=MaxData*(rand*2-1)/TimeSample*10;
%     StLine=interceptRandom+slopeRandom*(1:TimeSample)';
%     TrendyNoise=TrainingAllGood(:, :, i);
%     TrendyNoise(:, randomNumbers(4,i))=TrendyNoise(:, randomNumbers(4,i))+StLine;
%     TrendyData(:,:,i)=TrendyNoise;
%     
%     
%     
% end
% 
% 
% for i=1:8
%     figure(101); subplot(3,3,i); plot(AllGood(:,i));
%     figure(102); subplot(3,3,i); plot(ZeroingOut(:,i));
%     figure(103); subplot(3,3,i); plot(SuddenJumps(:,i));
%     figure(104); subplot(3,3,i); plot(RandomNoise(:,i));
%     figure(105); subplot(3,3,i); plot(TrendyNoise(:,i));
% end
% 
% % for i=1:8
% %     figure(101); subplot(3,3,i); plot(Normal(:,i,1));
% %     figure(102); subplot(3,3,i); plot(Missing(:,i,1));
% %     figure(103); subplot(3,3,i); plot(Jump(:,i,1));
% %     figure(104); subplot(3,3,i); plot(Random(:,i,1));
% %     figure(105); subplot(3,3,i); plot(Trend(:,i,1));
% % end
% 
% 
% 
% Normal=TrainingAllGood;
% Missing=MissingData;
% Jump=SuddenJumpData;
% Random=RandomData;
% Trend=TrendyData;
% MissingSensorInfor=randomNumbers;
% 
% % save ExptDataForDLTrain_4Mar.mat Normal Missing Jump Random Trend MissingSensorInfor
% 
% % save ExptDataForDLTrain_4Mar_normalized_New.mat Normal Missing Jump Random Trend MissingSensorInfor MaxValNormalize
% 
% 
% 
% 
