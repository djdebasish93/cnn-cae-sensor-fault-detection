% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
clc; clear; close all

load DataSet_C.mat

clearvars -except MissingSensorInfor


% load OneFaultyRecon_Missing_normalized_C.mat
% FaultType = 1; % 1 means missing

load OneFaultyRecon_Jump_normalized_C.mat
FaultType = 2; % 2 means outliers/jump

% load OneFaultyRecon_Random_normalized_C.mat
% FaultType = 3; % 3 means random

% load OneFaultyRecon_Trend_normalized_C.mat
% FaultType = 4; % 4 means trend


% missing, outliers, random, trend






clearvars Train_Loss Validation_Loss Test_Loss numEpochs

y_hat=double(y_hat);
y_hat_train=double(y_hat_train);

train_X2=permute(train_X, [2,3,1]);   % training input
train_Y2=permute(train_Y, [2,3,1]);   % actual training output
y_hat_train2=permute(y_hat_train, [2,3,1]);  % training output from DL
test_X2=permute(test_X, [2,3,1]);   % testing input
test_Y2=permute(test_Y, [2,3,1]);    % actual testing output
y_hat2=permute(y_hat, [2,3,1]);    % testing output from DL

clearvars train_X train_Y y_hat_train test_X test_Y y_hat

TrueFaultLocation = MissingSensorInfor(FaultType, :)';


%% Training Sensor fault localization

Diff_Train_Input_OutputDL = train_X2-y_hat_train2;

for i=1:size(train_X2, 3)   
    SensorNorm2_DiffDL_Train(i, :) = vecnorm(Diff_Train_Input_OutputDL(:,:,i), 2, 1);
    SensorNorm2_OutputDL_Train(i, :) = vecnorm(y_hat_train2(:,:,i), 2, 1); 
end

SensorNorm2_Train_Perc = SensorNorm2_DiffDL_Train./SensorNorm2_OutputDL_Train*100;

[~, FaultySensorLocationTrain] = max(SensorNorm2_Train_Perc, [], 2);
LocalizationAccuracyTrain =  FaultySensorLocationTrain ==TrueFaultLocation(1:8000,1);
AccuracyPercTrain = sum(LocalizationAccuracyTrain)/numel(LocalizationAccuracyTrain)*100

Ultimate_y_hat_train2 = train_X2;
for i=1:size(train_X2, 3)   
    Ultimate_y_hat_train2(:, FaultySensorLocationTrain(i), i) = y_hat_train2(:, FaultySensorLocationTrain(i), i);
end

%% testing sensor fault localization

Diff_Test_Input_OutputDL = test_X2-y_hat2;

for i=1:size(test_X2, 3)   
    SensorNorm2_DiffDL_Test(i, :) = vecnorm(Diff_Test_Input_OutputDL(:,:,i), 2, 1);
    SensorNorm2_OutputDL_Test(i, :) = vecnorm(y_hat2(:,:,i), 2, 1); 
end

SensorNorm2_Test_Perc = SensorNorm2_DiffDL_Test./SensorNorm2_OutputDL_Test*100;

[~, FaultySensorLocationTest] = max(SensorNorm2_Test_Perc, [], 2);
LocalizationAccuracyTest =  FaultySensorLocationTest ==TrueFaultLocation(8001:10000,1);
AccuracyPercTest = sum(LocalizationAccuracyTest)/numel(LocalizationAccuracyTest)*100

Ultimate_y_hat2 = test_X2;
for i=1:size(test_X2, 3)   
    Ultimate_y_hat2(:, FaultySensorLocationTest(i), i) = y_hat2(:, FaultySensorLocationTest(i), i);
end


SensorName={'S_1', 'S_2', 'S_3', 'S_4', 'S_5','S_6','S_7','S_8','S_9','S_{10}'};

for i=1:10
% figure(51);
% % figure('units','normalized','outerposition',[0 0 1 1], 'Color','w')
% subplot(5,2,i); subplot(5,2,i); plot(test_X2(:, i, 1), 'b',  'LineWidth',2);
% set(gca,'YTickLabel',[]);
% if i<9; set(gca,'XTickLabel',[]); end
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
% set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel(SensorName{i},'fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% % if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
% %  text( 0.5, 0.15, 'Missing at Sensor 7', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% if i==10; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% % end
% % set(gca, 'LooseInset', get(gca,'TightInset'))


figure(52); subplot(5,2,i);  
plot(test_Y2(:, i, 1), 'b',  'LineWidth',4); hold on; plot(Ultimate_y_hat2(:, i, 1), 'r',  'LineWidth',2);
% plot(test_X2(:,i,4), 'k', 'LineWidth', 2); hold on; plot(test_Y2(:, i, 4), 'b',  'LineWidth',2); hold on; plot(Ultimate_y_hat2(:, i, 4), 'r',  'LineWidth',2);
set(gca,'YTickLabel',[]);
if i<9; set(gca,'XTickLabel',[]); end
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel(SensorName{i},'fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
%  text( 0.5, 0.15, 'Reconstruction (Time History)', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
if i==10; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
if i==2; legend({'Actual', 'Reconstructed'},'Orientation','horizontal','Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman'); end

% figure(53); subplot(5,2,i); plot(f, P_testY2(:, i), 'b',  'LineWidth',2); hold on; plot(f, P_y_hat2(:, i), 'r',  'LineWidth',2);  xlim([0 40])
% set(gca,'YTickLabel',[]);
% if i<9; set(gca,'XTickLabel',[]); end
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
% set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel(SensorName{i},'fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% % if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
% %  text( 0.5, 0.15, 'Reconstruction (Frequency Content)', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% if i==9; xlabel('Frequency (Hz)','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% if i==10; xlabel('Frequency (Hz)','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% if i==2; legend({'Actual', 'Reconstructed'},'Orientation','horizontal','Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman'); end
    
end

%%

%% Error metrics [One slide at a time (error analysis of all the sensors at once but for only one second)]

ReconstructionErrorTrained=train_Y2-Ultimate_y_hat_train2;

% H infinity norm

for i=1:size(train_Y2,3)
%     SingularValErrorTrain(1,i)=svds(ReconstructionErrorTrained(:,:,i), 1);
%     SingularValMeasurementTrain(1,i)=svds(train_Y2(:,:,i), 1);
    
    FrobeniusNormErrorTrain(1,i)=norm(ReconstructionErrorTrained(:,:,i), 'fro');
    FrobeniusNormMeasurementTrain(1,i)=norm(train_Y2(:,:,i), 'fro');
    
    Norm2_ErrorTrain(1, i) = norm(ReconstructionErrorTrained(:,:,i), 2);
    Norm2_MeasurementTrain(1, i) = norm(train_Y2(:,:,i), 2);
    
    SensorNorm2_ErrorTrain(i, :) = vecnorm(ReconstructionErrorTrained(:,:,i), 2, 1);
    SensorNorm2_MeasurementTrain(i, :) = vecnorm(train_Y2(:,:,i), 2, 1);
    
%     N = vecnorm(A,p,dim)
    
end

% H_infNorm_Train=max(SingularValErrorTrain)/max(SingularValMeasurementTrain)
% H_2Norm_Train=sum(FrobeniusNormErrorTrain)/sum(FrobeniusNormMeasurementTrain)

NormFro_Train_Perc = FrobeniusNormErrorTrain./FrobeniusNormMeasurementTrain*100;
Norm2_Train_Perc = Norm2_ErrorTrain./Norm2_MeasurementTrain*100;

SensorNorm2_Train_Perc = SensorNorm2_ErrorTrain./SensorNorm2_MeasurementTrain*100;
AvgStdSensorTrainErrorPerc = [mean(max(SensorNorm2_Train_Perc, [], 2)), std(max(SensorNorm2_Train_Perc, [], 2))];

AvgStd_FroNorm_Train = [mean(NormFro_Train_Perc), std(NormFro_Train_Perc)];
AvgStd_2Norm_Train = [mean(Norm2_Train_Perc), std(Norm2_Train_Perc)];


% figure
% subplot(2,2,[1 2])
% plot(NormFro_Train_Perc); hold on
% plot(Norm2_Train_Perc);
% 
% subplot(223); histogram(NormFro_Train_Perc, 'Normalization','probability')
% subplot(224); histogram(Norm2_Train_Perc, 'Normalization','probability')


% figure
% subplot(221); histogram(NormFro_Train_Perc, 'Normalization','pdf')
% subplot(222); histogram(Norm2_Train_Perc, 'Normalization','pdf')
% 
% subplot(223); histogram(NormFro_Train_Perc, 'Normalization','probability')
% subplot(224); histogram(Norm2_Train_Perc, 'Normalization','probability')

    

ReconstructionErrorTest=test_Y2-Ultimate_y_hat2;

% XX=norm(ReconstructionErrorTest(:,1,1), 'fro')/norm(test_Y2(:,1,1), 'fro')*100

% H infinity norm

for i=1:size(test_Y2,3)
%     SingularValErrorTest(1,i)=svds(ReconstructionErrorTest(:,:,i), 1);
%     SingularValMeasurementTest(1,i)=svds(test_Y2(:,:,i), 1);
    
    FrobeniusNormErrorTest(1,i)=norm(ReconstructionErrorTest(:,:,i), 'fro');
    FrobeniusNormMeasurementTest(1,i)=norm(test_Y2(:,:,i), 'fro');
    
    Norm2_ErrorTest(1, i) = norm(ReconstructionErrorTest(:,:,i), 2);
    Norm2_MeasurementTest(1, i) = norm(test_Y2(:,:,i), 2);
    
    SensorNorm2_ErrorTest(i, :) = vecnorm(ReconstructionErrorTest(:,:,i), 2, 1);
    SensorNorm2_MeasurementTest(i, :) = vecnorm(test_Y2(:,:,i), 2, 1);
end

% H_infNorm_Test=max(SingularValErrorTest)/max(SingularValMeasurementTest)
% H_2Norm_Test=sum(FrobeniusNormErrorTest)/sum(FrobeniusNormMeasurementTest)

NormFro_Test_Perc = FrobeniusNormErrorTest./FrobeniusNormMeasurementTest*100;
Norm2_Test_Perc = Norm2_ErrorTest./Norm2_MeasurementTest*100;

SensorNorm2_Test_Perc = SensorNorm2_ErrorTest./SensorNorm2_MeasurementTest*100;
AvgStdSensorTestErrorPerc = [mean(max(SensorNorm2_Test_Perc, [], 2)), std(max(SensorNorm2_Test_Perc, [], 2))];

% figure
% plot(NormFro_Test_Perc); hold on
% plot(Norm2_Test_Perc);

AvgStd_FroNorm_Test = [mean(NormFro_Test_Perc), std(NormFro_Test_Perc)];
AvgStd_2Norm_Test = [mean(Norm2_Test_Perc), std(Norm2_Test_Perc)];




figure
subplot(221); histogram(NormFro_Train_Perc, 'Normalization','probability')
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
xlabel('Error(%)','fontsize',20,'fontweight','bold','FontName','Times New Roman');
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel('Prob','fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% legend({'Training', 'Validation', 'Testing'},'Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman') 
title('Training Error (Frobenius Norm)','fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');

subplot(222); histogram(Norm2_Train_Perc, 'Normalization','probability')
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
xlabel('Error(%)','fontsize',20,'fontweight','bold','FontName','Times New Roman');
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel('Prob','fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% legend({'Training', 'Validation', 'Testing'},'Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman') 
title('Training Error (2 Norm)','fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');

subplot(223); histogram(NormFro_Test_Perc, 'Normalization','probability')
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
xlabel('Error(%)','fontsize',20,'fontweight','bold','FontName','Times New Roman');
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel('Prob','fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% legend({'Training', 'Validation', 'Testing'},'Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman') 
title('Testing Error (Frobenius Norm)','fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');

subplot(224); histogram(Norm2_Test_Perc, 'Normalization','probability')
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
xlabel('Error(%)','fontsize',20,'fontweight','bold','FontName','Times New Roman');
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel('Prob','fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% legend({'Training', 'Validation', 'Testing'},'Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman') 
title('Testing Error (2 Norm)','fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');

ErrorTable = [AvgStd_FroNorm_Train; AvgStd_2Norm_Train; AvgStd_FroNorm_Test; AvgStd_2Norm_Test; AvgStdSensorTrainErrorPerc; AvgStdSensorTestErrorPerc]






