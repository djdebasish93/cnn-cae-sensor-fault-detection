% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
clc; clear; close all;

% load OneFaultyRecon_Jump.mat
% load OneFaultyRecon_Missing.mat
% load OneFaultyRecon_Random.mat
% load OneFaultyRecon_Trend.mat
% load OneFaultyRecon_Missing_normalized.mat

% load OneFaultyRecon_Missing_normalized_B.mat

load OneFaultyRecon_Missing_normalized_C.mat
% load OneFaultyRecon_Jump_normalized_C.mat
% load OneFaultyRecon_Random_normalized_C.mat
% load OneFaultyRecon_Trend_normalized_C.mat

% load OneFaultyRecon_Missing_normalized_D.mat

y_hat=double(y_hat);
y_hat_train=double(y_hat_train);

Epoch=1:numEpochs;

% ActualTest_Loss=Test_Loss(:,1)';

figure(1);
subplot(221); 
plot(Epoch, Train_Loss,'-b',  'LineWidth',2); hold on;
plot(Epoch, Validation_Loss,'-r',  'LineWidth',4); hold on;
plot(Epoch, Test_Loss,'-g',  'LineWidth',2); 
% xlim([0 350])
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
xlabel('Epoch','fontsize',20,'fontweight','bold','FontName','Times New Roman');
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel('Loss Function','fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
legend({'Training', 'Validation', 'Testing'},'Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman') 
% title('Reconstruction of Missing Data','fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');




train_X2=permute(train_X, [2,3,1]);
train_Y2=permute(train_Y, [2,3,1]);
y_hat_train2=permute(y_hat_train, [2,3,1]);
test_X2=permute(test_X, [2,3,1]);
test_Y2=permute(test_Y, [2,3,1]);
y_hat2=permute(y_hat, [2,3,1]);

clearvars train_X train_Y y_hat_train test_X test_Y y_hat


% for i=1:10
% %     figure(2); subplot(5,2,i); plot(train_X(1, :, i));   % actual train input
% %     figure(3); subplot(5,2,i); plot(train_Y(1, :, i));   % actual train output
% %     figure(4); subplot(5,2,i); plot(test_X(1, :, i));   % actual test input
% %     figure(5); subplot(5,2,i); plot(test_Y(1, :, i));   % actual test output
% %     
% %     figure(6); subplot(5,2,i); plot(y_hat(1, :, i));   % model test output
% %     figure(7); subplot(5,2,i); plot(y_hat_train(1, :, i));   % model test output
%     
% %     figure(11); subplot(5,2,i); plot(train_X(1, :, i), 'b'); hold on; plot(train_Y(1, :, i), 'r'); hold on; plot(y_hat_train(1, :, i), 'k');
% %     figure(12); subplot(5,2,i); plot(test_X(1, :, i), 'b'); hold on; plot(test_Y(1, :, i), 'r'); hold on; plot(y_hat(1, :, i), 'k');
% 
% figure(21); subplot(5,2,i); plot(train_X2(:, i, 1), 'b'); hold on; plot(train_Y2(:, i, 1), 'r'); hold on; plot(y_hat_train2(:, i, 1), 'k');
% figure(22); subplot(5,2,i); plot(test_X2(:, i, 1), 'b'); hold on; plot(test_Y2(:, i, 1), 'r'); hold on; plot(y_hat2(:, i, 1), 'k');
% end






%%
fs=200;

for i=1:10
[f,P_trainY2(:,i)] = DJ_FFT(train_Y2(:, i, 1), fs);
[~,P_y_hat_train2(:,i)] = DJ_FFT(y_hat_train2(:, i, 1), fs);
[~,P_testY2(:,i)] = DJ_FFT(test_Y2(:, i, 1), fs);
[~,P_y_hat2(:,i)] = DJ_FFT(y_hat2(:, i, 1), fs);


% figure(31); subplot(5,2,i); plot(f, P_trainY2(:, i), 'b'); hold on; plot(f, P_y_hat_train2(:, i), 'r');
% figure(32); subplot(5,2,i); plot(f, P_testY2(:, i), 'b'); hold on; plot(f, P_y_hat2(:, i), 'r'); 


end

%% Final Plots

% SensorName={'Acc1', 'Acc2', 'Acc3', 'Acc4', 'Acc5','Acc6','Acc7','Acc8','Acc9','Acc10'};

SensorName={'S_1', 'S_2', 'S_3', 'S_4', 'S_5','S_6','S_7','S_8','S_9','S_{10}'};

for i=1:10
figure(51);
% figure('units','normalized','outerposition',[0 0 1 1], 'Color','w')
subplot(5,2,i); subplot(5,2,i); plot(test_X2(:, i, 1), 'b',  'LineWidth',2);
set(gca,'YTickLabel',[]);
if i<9; set(gca,'XTickLabel',[]); end
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel(SensorName{i},'fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
%  text( 0.5, 0.15, 'Missing at Sensor 7', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
if i==10; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% end
% set(gca, 'LooseInset', get(gca,'TightInset'))


figure(52); subplot(5,2,i);  plot(test_Y2(:, i, 1), 'b',  'LineWidth',2); hold on; plot(y_hat2(:, i, 1), 'r',  'LineWidth',2);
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

figure(53); subplot(5,2,i); plot(f, P_testY2(:, i), 'b',  'LineWidth',2); hold on; plot(f, P_y_hat2(:, i), 'r',  'LineWidth',2);  xlim([0 40])
set(gca,'YTickLabel',[]);
if i<9; set(gca,'XTickLabel',[]); end
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel(SensorName{i},'fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
%  text( 0.5, 0.15, 'Reconstruction (Frequency Content)', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
if i==9; xlabel('Frequency (Hz)','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
if i==10; xlabel('Frequency (Hz)','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
if i==2; legend({'Actual', 'Reconstructed'},'Orientation','horizontal','Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman'); end
    
end



%% God Level Error Analysis

%% Error metrics [One slide at a time (error analysis of all the sensors at once but for only one second)]

ReconstructionErrorTrained=train_Y2-y_hat_train2;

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

    

ReconstructionErrorTest=test_Y2-y_hat2;

% XX=norm(ReconstructionErrorTest(:,1,1), 'fro')/norm(test_Y2(:,1,1), 'fro')*100

% H infinity norm

for i=1:size(test_Y2,3)
    SingularValErrorTest(1,i)=svds(ReconstructionErrorTest(:,:,i), 1);
    SingularValMeasurementTest(1,i)=svds(test_Y2(:,:,i), 1);
    
    FrobeniusNormErrorTest(1,i)=norm(ReconstructionErrorTest(:,:,i), 'fro');
    FrobeniusNormMeasurementTest(1,i)=norm(test_Y2(:,:,i), 'fro');
    
    Norm2_ErrorTest(1, i) = norm(ReconstructionErrorTest(:,:,i), 2);
    Norm2_MeasurementTest(1, i) = norm(test_Y2(:,:,i), 2);
    
    SensorNorm2_ErrorTest(i, :) = vecnorm(ReconstructionErrorTest(:,:,i), 2, 1);
    SensorNorm2_MeasurementTest(i, :) = vecnorm(test_Y2(:,:,i), 2, 1);
end

H_infNorm_Test=max(SingularValErrorTest)/max(SingularValMeasurementTest)
H_2Norm_Test=sum(FrobeniusNormErrorTest)/sum(FrobeniusNormMeasurementTest)

NormFro_Test_Perc = FrobeniusNormErrorTest./FrobeniusNormMeasurementTest*100;
Norm2_Test_Perc = Norm2_ErrorTest./Norm2_MeasurementTest*100;

SensorNorm2_Test_Perc = SensorNorm2_ErrorTest./SensorNorm2_MeasurementTest*100;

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

ErrorTable = [AvgStd_FroNorm_Train; AvgStd_2Norm_Train; AvgStd_FroNorm_Test; AvgStd_2Norm_Test]


%% 


% to decrease the relative error we can try to increase the forcing
% function amplitude.......

% try to do testing with different kinds of forcing function say sinusoidal
% function and all....




for i=1:10
figure(101);
% figure('units','normalized','outerposition',[0 0 1 1], 'Color','w')
subplot(5,2,i); subplot(5,2,i); plot(train_X2(:, i, 1), 'b',  'LineWidth',2);
set(gca,'YTickLabel',[]);
if i<9; set(gca,'XTickLabel',[]); end
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel(SensorName{i},'fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
%  text( 0.5, 0.15, 'Missing at Sensor 7', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
if i==10; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% end
% set(gca, 'LooseInset', get(gca,'TightInset'))


figure(102); subplot(5,2,i);  plot(train_Y2(:, i, 1), 'b',  'LineWidth',2); %hold on; plot(y_hat2(:, i, 1), 'r',  'LineWidth',2);
set(gca,'YTickLabel',[]);
if i<9; set(gca,'XTickLabel',[]); end
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel(SensorName{i},'fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
%  text( 0.5, 0.15, 'Reconstruction (Time History)', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
if i==10; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% if i==2; legend({'Actual', 'Reconstructed'},'Orientation','horizontal','Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman'); end
% 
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



    
    
    
    