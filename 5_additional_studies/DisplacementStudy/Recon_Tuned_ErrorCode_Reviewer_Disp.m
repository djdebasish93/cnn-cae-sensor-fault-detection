% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
% here we are doing MSE as an error metric

clc; clear; close all;

%% Loading main data (before training)

load DataSet_Disp_E_1Faulty.mat

% clearvars -except MissingSensorInfor data_mean data_std

% WindowNo = 1;

% return


%% Loading the data obtained from the deep learning

% WindowNo = 1;
% load('SingleFaultRecon_Missing1.mat')
% FaultType = 1; % 1 means missing
% test_X = Missing1(:, :, 8001:end);

WindowNo = 30;
load SingleFaultRecon_Jump1.mat
FaultType = 2; % 2 means outliers/jump
test_X = Jump1(:, :, 8001:end);

% WindowNo = 30;
% load SingleFaultRecon_Random1.mat
% FaultType = 3; % 3 means random
% test_X = Random1(:, :, 8001:end);

% WindowNo = 25;
% load SingleFaultRecon_Trend1.mat
% FaultType = 4; % 4 means trend
% test_X = Trend1(:, :, 8001:end);



%%

y_hat=double(y_hat);
y_hat_train=double(y_hat_train);

Epoch=1:numEpochs;

% ActualTest_Loss=Test_Loss(:,1)';

figure(1);
subplot(221); 
plot(Epoch, Train_Loss,'-b',  'LineWidth',2); hold on;
% plot(Epoch, Validation_Loss,'-r',  'LineWidth',4); hold on;
plot(Epoch, Test_Loss,'-r',  'LineWidth',2); 
% xlim([0 350])
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'on', 'YGrid', 'on', 'LineWidth', 2);
xlabel('Epoch','fontsize',24,'fontweight','bold','FontName','Times New Roman');
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel('Loss Function','fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
legend({'Training', 'Testing'},'Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman') 
% title('Reconstruction of Missing Data','fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');

ax2 = axes('Position',[.7 .7 .2 .2])
plot(Epoch, Train_Loss,'-b',  'LineWidth',2); hold on;
% plot(Epoch, Validation_Loss,'-r',  'LineWidth',4); hold on;
plot(Epoch, Test_Loss,'-r',  'LineWidth',2); 
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'on', 'YGrid', 'on', 'LineWidth', 2);
xlim([140 200])
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)

% figure(1);
% subplot(221); 
% plot(Epoch, Train_Loss,'-b',  'LineWidth',2); hold on;
% plot(Epoch, Validation_Loss,'-r',  'LineWidth',4); hold on;
% plot(Epoch, Test_Loss,'-g',  'LineWidth',2); 
% % xlim([0 350])
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'on', 'YGrid', 'on', 'LineWidth', 2);
% xlabel('Epoch','fontsize',20,'fontweight','bold','FontName','Times New Roman');
% set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel('Loss Function','fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% legend({'Training', 'Validation', 'Testing'},'Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman') 
% % title('Reconstruction of Missing Data','fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% 
% ax2 = axes('Position',[.7 .7 .2 .2])
% plot(Epoch, Train_Loss,'-b',  'LineWidth',2); hold on;
% plot(Epoch, Validation_Loss,'-r',  'LineWidth',4); hold on;
% plot(Epoch, Test_Loss,'-g',  'LineWidth',2); 
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'on', 'YGrid', 'on', 'LineWidth', 2);
% xlim([140 200])
% set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)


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

%%
fs=200;

for i=1:10
[f,P_trainY2(:,i)] = DJ_FFT(train_Y2(:, i, WindowNo), fs);
[~,P_y_hat_train2(:,i)] = DJ_FFT(y_hat_train2(:, i, WindowNo), fs);
[~,P_testY2(:,i)] = DJ_FFT(test_Y2(:, i, WindowNo), fs);
[~,P_y_hat2(:,i)] = DJ_FFT(y_hat2(:, i, WindowNo), fs);


% figure(31); subplot(5,2,i); plot(f, P_trainY2(:, i), 'b'); hold on; plot(f, P_y_hat_train2(:, i), 'r');
% figure(32); subplot(5,2,i); plot(f, P_testY2(:, i), 'b'); hold on; plot(f, P_y_hat2(:, i), 'r'); 


end

%% Final Plots (Testing data plot)

% SensorName={'Acc1', 'Acc2', 'Acc3', 'Acc4', 'Acc5','Acc6','Acc7','Acc8','Acc9','Acc10'};

SensorName={'S_1', 'S_2', 'S_3', 'S_4', 'S_5','S_6','S_7','S_8','S_9','S_{10}'};


% 
% for i=1:10
% figure(51);
% % figure('units','normalized','outerposition',[0 0 1 1], 'Color','w')
%  subplot(10,2,2*i-1); plot(test_X2(:, i, WindowNo), 'b',  'LineWidth',2);
% % set(gca,'YTickLabel',[]);
% if i<10; set(gca,'XTickLabel',[]); end
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
% set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel(SensorName{i},'fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% % if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
% %  text( 0.5, 0.15, 'Missing at Sensor 7', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% % if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% if i==10; xlabel('Time Sample','fontsize',24,'fontweight','bold','FontName','Times New Roman'); end
% if i==1; title('(a) Input','fontsize',24,'fontweight','bold','FontName','Times New Roman'); end
% % end
% % set(gca, 'LooseInset', get(gca,'TightInset'))
% 
% 
% figure(51); subplot(10,2,2*i);  plot(test_Y2(:, i, WindowNo), 'k',  'LineWidth',2); hold on; plot(y_hat2(:, i, WindowNo), 'r',  'LineWidth',2);
% % set(gca,'YTickLabel',[]);
% if i<10; set(gca,'XTickLabel',[]); end
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
% set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel(SensorName{i},'fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% % if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
% %  text( 0.5, 0.15, 'Reconstruction (Time History)', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% % if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% if i==10; xlabel('Time Sample','fontsize',24,'fontweight','bold','FontName','Times New Roman'); end
% if i==1; legend({'Actual', 'Reconstructed'},'Orientation','horizontal','Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman'); end
% if i==1; title('(b) Output','fontsize',24,'fontweight','bold','FontName','Times New Roman'); end
% 
% figure(53); subplot(10,2,2*i); plot(f, P_testY2(:, i), 'k',  'LineWidth',2); hold on; plot(f, P_y_hat2(:, i), 'r',  'LineWidth',2);  xlim([0 40])
% % set(gca,'YTickLabel',[]);
% if i<10; set(gca,'XTickLabel',[]); end
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
% set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel(SensorName{i},'fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% % if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
% %  text( 0.5, 0.15, 'Reconstruction (Frequency Content)', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% % if i==9; xlabel('Frequency (Hz)','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% if i==10; xlabel('Frequency (Hz)','fontsize',24,'fontweight','bold','FontName','Times New Roman'); end
% if i==1; legend({'Actual', 'Reconstructed'},'Orientation','horizontal','Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman'); end
%     
% end



for i=1:10
figure(51);
% figure('units','normalized','outerposition',[0 0 1 1], 'Color','w')
 subplot(10,3,3*i-2); plot(test_X2(:, i, WindowNo), 'b',  'LineWidth',2);
% set(gca,'YTickLabel',[]);
if i<10; set(gca,'XTickLabel',[]); end
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel(SensorName{i},'fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% ylim([-0.5 0.5])
% if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
%  text( 0.5, 0.15, 'Missing at Sensor 7', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
if i==10; xlabel('Time Sample','fontsize',28,'fontweight','bold','FontName','Times New Roman'); end
if i==1; title('(a) Input','fontsize',28,'fontweight','bold','FontName','Times New Roman'); end
% end
% set(gca, 'LooseInset', get(gca,'TightInset'))


figure(51); subplot(10,3,3*i-1);  plot(test_Y2(:, i, WindowNo), 'k',  'LineWidth',2); hold on; plot(y_hat2(:, i, WindowNo), 'r',  'LineWidth',2);
% set(gca,'YTickLabel',[]);
if i<10; set(gca,'XTickLabel',[]); end
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel(SensorName{i},'fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% ylim([-0.5 0.5])
% if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
%  text( 0.5, 0.15, 'Reconstruction (Time History)', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
if i==10; xlabel('Time Sample','fontsize',28,'fontweight','bold','FontName','Times New Roman'); end
if i==1; legend({'Actual', 'Reconstructed'},'Orientation','vertical','Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman'); end
if i==1; title('(b) Output','fontsize',28,'fontweight','bold','FontName','Times New Roman'); end

figure(51); subplot(10,3,3*i); plot(f, P_testY2(:, i), 'k',  'LineWidth',2); hold on; plot(f, P_y_hat2(:, i), 'r',  'LineWidth',2);  xlim([0 40])
% set(gca,'YTickLabel',[]);
if i<10; set(gca,'XTickLabel',[]); end
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel(SensorName{i},'fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% ylim([0 0.2])
% if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
%  text( 0.5, 0.15, 'Reconstruction (Frequency Content)', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% if i==9; xlabel('Frequency (Hz)','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
if i==10; xlabel('Frequency (Hz)','fontsize',28,'fontweight','bold','FontName','Times New Roman'); end
if i==1; legend({'Actual', 'Reconstructed'},'Orientation','vertical','Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman'); end
if i==1; title('(c) Frequency content of output','fontsize',28,'fontweight','bold','FontName','Times New Roman'); end
end



%% Training data plot

for i=1:10
figure(101);
% figure('units','normalized','outerposition',[0 0 1 1], 'Color','w')
subplot(10,2,2*i-1); plot(train_X2(:, i, WindowNo), 'b',  'LineWidth',2);
% set(gca,'YTickLabel',[]);
if i<10; set(gca,'XTickLabel',[]); end
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel(SensorName{i},'fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% ylim([-0.5 0.5])
% if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
%  text( 0.5, 0.15, 'Missing at Sensor 7', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
if i==10; xlabel('Time Sample','fontsize',28,'fontweight','bold','FontName','Times New Roman'); end
if i==1; title('(a) Input','fontsize',28,'fontweight','bold','FontName','Times New Roman'); end
% end
% set(gca, 'LooseInset', get(gca,'TightInset'))


figure(101); subplot(10,2,2*i);  plot(train_Y2(:, i, WindowNo), 'b',  'LineWidth',2); %hold on; plot(y_hat2(:, i, 1), 'r',  'LineWidth',2);
% set(gca,'YTickLabel',[]);
if i<10; set(gca,'XTickLabel',[]); end
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel(SensorName{i},'fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% ylim([-0.5 0.5])
% if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
%  text( 0.5, 0.15, 'Reconstruction (Time History)', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
if i==10; xlabel('Time Sample','fontsize',28,'fontweight','bold','FontName','Times New Roman'); end
if i==1; title('(b) Output','fontsize',28,'fontweight','bold','FontName','Times New Roman'); end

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

% return

%%


TrueFaultLocation = MissingSensorInfor(FaultType, :)';


%% Training Sensor fault localization

Diff_Train_Input_OutputDL = train_X2-y_hat_train2;

for i=1:size(train_X2, 3)   
    SensorNorm2_DiffDL_Train(i, :) = vecnorm(Diff_Train_Input_OutputDL(:,:,i), 2, 1);
    SensorNorm2_OutputDL_Train(i, :) = vecnorm(y_hat_train2(:,:,i), 2, 1); 
end

SensorNorm2_Train_Perc = SensorNorm2_DiffDL_Train./SensorNorm2_OutputDL_Train*100;

[~, FaultySensorLocationTrain] = max(SensorNorm2_Train_Perc, [], 2);
LocalizationAccuracyTrain =  FaultySensorLocationTrain ==TrueFaultLocation(1:7200,1);
AccuracyPercTrain = sum(LocalizationAccuracyTrain)/numel(LocalizationAccuracyTrain)*100

Ultimate_y_hat_train2 = train_X2;
for i=1:size(train_X2, 3)   
    Ultimate_y_hat_train2(:, FaultySensorLocationTrain(i), i) = y_hat_train2(:, FaultySensorLocationTrain(i), i);
end

%% testing sensor fault localization

tic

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

toc

SensorName={'S_1', 'S_2', 'S_3', 'S_4', 'S_5','S_6','S_7','S_8','S_9','S_{10}'};
% 
% for i=1:10
% % figure(51);
% % % figure('units','normalized','outerposition',[0 0 1 1], 'Color','w')
% % subplot(5,2,i); subplot(5,2,i); plot(test_X2(:, i, 1), 'b',  'LineWidth',2);
% % set(gca,'YTickLabel',[]);
% % if i<9; set(gca,'XTickLabel',[]); end
% % set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
% % set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% % ylabel(SensorName{i},'fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% % % if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
% % %  text( 0.5, 0.15, 'Missing at Sensor 7', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% % if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% % if i==10; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% % % end
% % % set(gca, 'LooseInset', get(gca,'TightInset'))
% 
% 
% % figure(151); subplot(10,2,2*i);  
% % plot(test_Y2(:, i, WindowNo), 'b',  'LineWidth',4); hold on; plot(Ultimate_y_hat2(:, i, WindowNo), 'r',  'LineWidth',2);
% % % plot(test_X2(:,i,4), 'k', 'LineWidth', 2); hold on; plot(test_Y2(:, i, 4), 'b',  'LineWidth',2); hold on; plot(Ultimate_y_hat2(:, i, 4), 'r',  'LineWidth',2);
% % % set(gca,'YTickLabel',[]);
% % if i<10; set(gca,'XTickLabel',[]); end
% % set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
% % set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% % ylabel(SensorName{i},'fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% % % if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
% % %  text( 0.5, 0.15, 'Reconstruction (Time History)', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% % % if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% % if i==10; xlabel('Time Sample','fontsize',24,'fontweight','bold','FontName','Times New Roman'); end
% % if i==1; legend({'Actual', 'Reconstructed'},'Orientation','horizontal','Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman'); end
% 
% % figure(53); subplot(5,2,i); plot(f, P_testY2(:, i), 'b',  'LineWidth',2); hold on; plot(f, P_y_hat2(:, i), 'r',  'LineWidth',2);  xlim([0 40])
% % set(gca,'YTickLabel',[]);
% % if i<9; set(gca,'XTickLabel',[]); end
% % set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
% % set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% % ylabel(SensorName{i},'fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% % % if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
% % %  text( 0.5, 0.15, 'Reconstruction (Frequency Content)', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% % if i==9; xlabel('Frequency (Hz)','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% % if i==10; xlabel('Frequency (Hz)','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% % if i==2; legend({'Actual', 'Reconstructed'},'Orientation','horizontal','Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman'); end
%     
% end



%% Error metrics 

ReconstructionErrorTrained=train_Y2-Ultimate_y_hat_train2;

ReconstructionErrorTest=test_Y2-Ultimate_y_hat2;


ReconstructionErrorTrained_2D = reshape(permute(ReconstructionErrorTrained, [1 3 2]), [], size(ReconstructionErrorTrained, 2));

train_Y2_2D = reshape(permute(train_Y2, [1 3 2]), [], size(train_Y2, 2));

ReconstructionErrorTest_2D = reshape(permute(ReconstructionErrorTest, [1 3 2]), [], size(ReconstructionErrorTest, 2));

test_Y2_2D = reshape(permute(test_Y2, [1 3 2]), [], size(test_Y2, 2));


FrobNorm_Errors_Train = [norm(ReconstructionErrorTrained_2D, 'fro')/norm(train_Y2_2D, 'fro')].^2*100;
Norm2_Errors_Train = [norm(ReconstructionErrorTrained_2D, 2)/norm(train_Y2_2D, 2)].^2*100;

FrobNorm_Errors_Test = [norm(ReconstructionErrorTest_2D, 'fro')/norm(test_Y2_2D, 'fro')].^2*100;
Norm2_Errors_Test = [norm(ReconstructionErrorTest_2D, 2)/norm(test_Y2_2D, 2)].^2*100;

ErrorTable = [FrobNorm_Errors_Train, Norm2_Errors_Train, FrobNorm_Errors_Test, Norm2_Errors_Test]








%% 

BarPlotData = (SensorNorm2_Test_Perc(WindowNo, :)/100).^2;

figure(505)
subplot(2,2,1)
hBar = bar(BarPlotData);
hold on;
plot([0 11], [0.2 0.2],  '--r',  'LineWidth',2)

set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
xlabel('Sensor','fontsize',20,'fontweight','bold','FontName','Times New Roman');
set(gca,'FontSize',20,'fontweight','bold','linewidth',1.5, 'FontName','Times New Roman')
 xlim([0 11])
xticks(1:10)
xticklabels({'S_1', 'S_2', 'S_3', 'S_4', 'S_5', 'S_6', 'S_7', 'S_8', 'S_9', 'S_{10}'})
ylabel('\delta','fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
 ylim([0 1])
set(gca,'FontSize',20,'fontweight','bold','linewidth',1.5)



%% Input and Output of the framework (test data)


for i=1:10
figure(600);
% figure('units','normalized','outerposition',[0 0 1 1], 'Color','w')
 subplot(10,2,2*i-1); plot(test_X2(:, i, WindowNo), 'b',  'LineWidth',2);
% set(gca,'YTickLabel',[]);
if i<10; set(gca,'XTickLabel',[]); end
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel(SensorName{i},'fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% ylim([-0.5 0.5])
% if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
%  text( 0.5, 0.15, 'Missing at Sensor 7', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
if i==10; xlabel('Time Sample','fontsize',28,'fontweight','bold','FontName','Times New Roman'); end
if i==1; title('(a) Input','fontsize',28,'fontweight','bold','FontName','Times New Roman'); end
% end
% set(gca, 'LooseInset', get(gca,'TightInset'))


figure(600); subplot(10,2,2*i);  
plot(test_Y2(:, i, WindowNo), 'k',  'LineWidth',4); hold on; plot(Ultimate_y_hat2(:, i, WindowNo), 'r',  'LineWidth',2);
% plot(test_X2(:,i,4), 'k', 'LineWidth', 2); hold on; plot(test_Y2(:, i, 4), 'b',  'LineWidth',2); hold on; plot(Ultimate_y_hat2(:, i, 4), 'r',  'LineWidth',2);
% set(gca,'YTickLabel',[]);
if i<10; set(gca,'XTickLabel',[]); end
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel(SensorName{i},'fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% ylim([-0.5 0.5])
% if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
%  text( 0.5, 0.15, 'Reconstruction (Time History)', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
if i==10; xlabel('Time Sample','fontsize',28,'fontweight','bold','FontName','Times New Roman'); end
if i==1; legend({'Actual', 'Reconstructed'},'Orientation','vertical','Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman'); end
if i==1; title('(b) Output','fontsize',28,'fontweight','bold','FontName','Times New Roman'); end

% figure(51); subplot(10,2,2*i);  plot(test_Y2(:, i, WindowNo), 'k',  'LineWidth',2); hold on; plot(y_hat2(:, i, WindowNo), 'r',  'LineWidth',2);
% % set(gca,'YTickLabel',[]);
% if i<10; set(gca,'XTickLabel',[]); end
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
% set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel(SensorName{i},'fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% % if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
% %  text( 0.5, 0.15, 'Reconstruction (Time History)', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% % if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% if i==10; xlabel('Time Sample','fontsize',24,'fontweight','bold','FontName','Times New Roman'); end
% if i==1; legend({'Actual', 'Reconstructed'},'Orientation','horizontal','Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman'); end
% if i==1; title('(b) Output','fontsize',24,'fontweight','bold','FontName','Times New Roman'); end
% 
% figure(53); subplot(10,2,2*i); plot(f, P_testY2(:, i), 'k',  'LineWidth',2); hold on; plot(f, P_y_hat2(:, i), 'r',  'LineWidth',2);  xlim([0 40])
% % set(gca,'YTickLabel',[]);
% if i<10; set(gca,'XTickLabel',[]); end
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
% set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel(SensorName{i},'fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% % if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
% %  text( 0.5, 0.15, 'Reconstruction (Frequency Content)', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% % if i==9; xlabel('Frequency (Hz)','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% if i==10; xlabel('Frequency (Hz)','fontsize',24,'fontweight','bold','FontName','Times New Roman'); end
% if i==1; legend({'Actual', 'Reconstructed'},'Orientation','horizontal','Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman'); end
    
end



% x = -2*pi:pi/100:2*pi;
% y1 = sin(x);
% y2 = 0.5*cos(x);
% y3 = 0.25*sin(2*x);
% y4 = 0.75*cos(2*x);
% 
% figure
% plot(x,y1,x,y2,x,y3,x,y4,  'LineWidth',2)
% xlim([-2*pi, 2*pi])
% set(gca,'XTickLabel',[]);
% set(gca,'YTickLabel',[]);
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);



