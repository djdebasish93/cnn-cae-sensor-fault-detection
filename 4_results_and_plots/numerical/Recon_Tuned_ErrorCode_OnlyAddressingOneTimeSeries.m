% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
% here we are doing MSE as an error metric

clc; clear; close all;

%% Loading main data (before training)

load DataSet_E_1Faulty.mat

% clearvars -except MissingSensorInfor data_mean data_std

WindowNo = 25;

%% Loading the data obtained from the deep learning

% load('SingleFaultRecon_Missing1.mat')
% FaultType = 1; % 1 means missing
% test_X = Missing1(:, :, 8001:end);

% load SingleFaultRecon_Jump1.mat
% FaultType = 2; % 2 means outliers/jump
% test_X = Jump1(:, :, 8001:end);

% load SingleFaultRecon_Random1.mat
% FaultType = 3; % 3 means random
% test_X = Random1(:, :, 8001:end);

load SingleFaultRecon_Trend1.mat
FaultType = 4; % 4 means trend
test_X = Trend1(:, :, 8001:end);



%%

y_hat=double(y_hat);
y_hat_train=double(y_hat_train);

Epoch=1:numEpochs;

% ActualTest_Loss=Test_Loss(:,1)';

% figure(1);
% subplot(221); 
% plot(Epoch, Train_Loss,'-b',  'LineWidth',2); hold on;
% plot(Epoch, Validation_Loss,'-r',  'LineWidth',4); hold on;
% plot(Epoch, Test_Loss,'-g',  'LineWidth',2); 
% % xlim([0 350])
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
% xlabel('Epoch','fontsize',20,'fontweight','bold','FontName','Times New Roman');
% set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel('Loss Function','fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% legend({'Training', 'Validation', 'Testing'},'Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman') 
% % title('Reconstruction of Missing Data','fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');


% train_X2=permute(train_X, [2,3,1]);
% train_Y2=permute(train_Y, [2,3,1]);
% y_hat_train2=permute(y_hat_train, [2,3,1]);
% test_X2=permute(test_X_single_fault, [2,3,1]);
% test_Y2=permute(test_Y_single_fault, [2,3,1]);
% y_hat2=permute(y_hat, [2,3,1]);

% Sudhee did one mistake in the python file. test_X_single_fault and the
% y_hat are the same

train_X0=permute(train_X, [2,3,1]);
train_Y0=permute(train_Y, [2,3,1]);
y_hat_train0=permute(y_hat_train, [2,3,1]);
% test_X0=permute(test_X_single_fault, [2,3,1]);
test_Y0=permute(test_Y_single_fault, [2,3,1]);
y_hat0=permute(y_hat, [2,3,1]);
test_X0 = test_X;


train_X2 = train_X0.*data_std+data_mean;
train_Y2 = train_Y0.*data_std+data_mean;
y_hat_train2 = y_hat_train0.*data_std+data_mean;
test_X2 =  test_X0.*data_std+data_mean;
test_Y2 = test_Y0.*data_std+data_mean;
y_hat2 = y_hat0.*data_std+data_mean;


clearvars train_X train_Y y_hat_train test_X test_Y y_hat 
% train_X0 train_Y0 y_hat_train0 test_X0 test_Y0 y_hat0




TrueFaultLocation = MissingSensorInfor(FaultType, :)';


%% Training Sensor fault localization

% Diff_Train_Input_OutputDL = train_X2-y_hat_train2;
% 
% for i=1:size(train_X2, 3)   
%     SensorNorm2_DiffDL_Train(i, :) = vecnorm(Diff_Train_Input_OutputDL(:,:,i), 2, 1);
%     SensorNorm2_OutputDL_Train(i, :) = vecnorm(y_hat_train2(:,:,i), 2, 1); 
% end
% 
% SensorNorm2_Train_Perc = SensorNorm2_DiffDL_Train./SensorNorm2_OutputDL_Train*100;
% 
% [~, FaultySensorLocationTrain] = max(SensorNorm2_Train_Perc, [], 2);
% LocalizationAccuracyTrain =  FaultySensorLocationTrain ==TrueFaultLocation(1:8000,1);
% AccuracyPercTrain = sum(LocalizationAccuracyTrain)/numel(LocalizationAccuracyTrain)*100
% 
% Ultimate_y_hat_train2 = train_X2;
% for i=1:size(train_X2, 3)   
%     Ultimate_y_hat_train2(:, FaultySensorLocationTrain(i), i) = y_hat_train2(:, FaultySensorLocationTrain(i), i);
% end
% 
% % OnlyFaultyTrainingSeries = 
% 
% 

% WindowNo = 1;
% for i=1:10
% figure(103); subplot(5,2,i);  plot(train_X2(:, i, WindowNo), 'b',  'LineWidth',2); hold on; plot(y_hat_train2(:, i, 1), 'r',  'LineWidth',2);...
%     hold on; plot(train_Y2(:, i, 1), 'k',  'LineWidth',2);
% end

FaultySensorLocationTrain = TrueFaultLocation(1:8000,1);

for i= 1:size(train_X2, 3) 
    ExactTrainingTrueData(i,:) = train_Y2(:, FaultySensorLocationTrain(i), i);
    ObtainedTrainingData(i,:) = y_hat_train2(:, FaultySensorLocationTrain(i), i);
end

temp1 = ExactTrainingTrueData';
ExactTrainingTrueData_proper = temp1(:)';

temp2 = ObtainedTrainingData';
ObtainedTrainingData_proper = temp2(:)';

ReconErrCAE_Train = (norm(ObtainedTrainingData_proper-ExactTrainingTrueData_proper)/norm(ExactTrainingTrueData_proper))^2*100



%% testing sensor fault localization
% 
% Diff_Test_Input_OutputDL = test_X2-y_hat2;
% 
% for i=1:size(test_X2, 3)   
%     SensorNorm2_DiffDL_Test(i, :) = vecnorm(Diff_Test_Input_OutputDL(:,:,i), 2, 1);
%     SensorNorm2_OutputDL_Test(i, :) = vecnorm(y_hat2(:,:,i), 2, 1); 
% end
% 
% SensorNorm2_Test_Perc = SensorNorm2_DiffDL_Test./SensorNorm2_OutputDL_Test*100;
% 
% [~, FaultySensorLocationTest] = max(SensorNorm2_Test_Perc, [], 2);
% LocalizationAccuracyTest =  FaultySensorLocationTest ==TrueFaultLocation(8001:10000,1);
% AccuracyPercTest = sum(LocalizationAccuracyTest)/numel(LocalizationAccuracyTest)*100
% 
% Ultimate_y_hat2 = test_X2;
% for i=1:size(test_X2, 3)   
%     Ultimate_y_hat2(:, FaultySensorLocationTest(i), i) = y_hat2(:, FaultySensorLocationTest(i), i);
% end

FaultySensorLocationTest = TrueFaultLocation(8001:10000,1);



for i= 1:size(test_X2, 3) 
    ExactTestingTrueData(i,:) = test_Y2(:, FaultySensorLocationTest(i), i);
    ObtainedTestingData(i,:) = y_hat2(:, FaultySensorLocationTest(i), i);
end

temp3 = ExactTestingTrueData';
ExactTestingTrueData_proper = temp3(:)';

temp4 = ObtainedTestingData';
ObtainedTestingData_proper = temp4(:)';

ReconErrCAE_Test = (norm(ObtainedTestingData_proper-ExactTestingTrueData_proper)/norm(ExactTestingTrueData_proper))^2*100




