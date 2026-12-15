% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
clc; clear; close all

% load OneFaulty_Classifier_DataC_e200.mat
% load OneFaulty_Classifier_DataC.mat
% load Expt_OneFaulty_Classifier_DataC_e200.mat
load Classifier.mat

Epoch = 1:numel(train_loss);

figure(11);
subplot(221); 
plot(Epoch, train_loss,'-b',  'LineWidth',2); hold on;
% plot(Epoch, val_loss,'-r',  'LineWidth',4); hold on;
plot(Epoch, test_loss,'-r',  'LineWidth',2); 
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'on', 'YGrid', 'on', 'LineWidth', 2);
xlabel('Epoch','fontsize',24,'fontweight','bold','FontName','Times New Roman');
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel('Loss','fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
legend({'Training', 'Testing'},'Location','southeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman') 

ax2 = axes('Position',[.7 .7 .2 .2])
plot(Epoch, train_loss,'-b',  'LineWidth',2); hold on;
% plot(Epoch, val_loss,'-r',  'LineWidth',4); hold on;
plot(Epoch, test_loss,'-r',  'LineWidth',2); 
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'on', 'YGrid', 'on', 'LineWidth', 2);
xlim([140 200])
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)

% figure(11);
% subplot(221); 
% plot(Epoch, train_loss,'-b',  'LineWidth',2); hold on;
% plot(Epoch, val_loss,'-r',  'LineWidth',4); hold on;
% plot(Epoch, test_loss,'-g',  'LineWidth',2); 
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'on', 'YGrid', 'on', 'LineWidth', 2);
% xlabel('Epoch','fontsize',24,'fontweight','bold','FontName','Times New Roman');
% set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel('Loss','fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% legend({'Training', 'Validation', 'Testing'},'Location','southeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman') 
% 
% ax2 = axes('Position',[.7 .7 .2 .2])
% plot(Epoch, train_loss,'-b',  'LineWidth',2); hold on;
% plot(Epoch, val_loss,'-r',  'LineWidth',4); hold on;
% plot(Epoch, test_loss,'-g',  'LineWidth',2); 
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'on', 'YGrid', 'on', 'LineWidth', 2);
% xlim([140 200])
% set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)












% ConfMat = double(confusion_matrix);
ConfMat = confusionmat(test_Y', y_hat_test');

% % Accuracy = readmatrix('batch50_epoch100_acc_TrVaTe.csv');
% % Loss = readmatrix('batch50_epoch100_loss_TrVaTe.csv');
% % ConfMat = readmatrix('batch50_epoch100_confusion_matrix.csv'); 
% 
% load Accuracy.mat 
% load ConfMat.mat 
% load Loss.mat 
% 
% % Training, Validation, Testing
% 
% Epoch=1:100;
% 
% figure(1);
% subplot(221); 
% plot(Epoch, Loss(1,:),'-b',  'LineWidth',2); hold on;
% plot(Epoch, Loss(2,:),'-r',  'LineWidth',2); hold on;
% plot(Epoch, Loss(3,:),'-g',  'LineWidth',2); 
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'on', 'YGrid', 'on', 'LineWidth', 2);
% xlabel('Epoch','fontsize',24,'fontweight','bold','FontName','Times New Roman');
% set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel('Loss','fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% legend({'Training', 'Validation', 'Testing'},'Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman') 
% 
% subplot(222); 
% plot(Epoch, 100*Accuracy(1,:),'-b',  'LineWidth',2); hold on;
% plot(Epoch, 100*Accuracy(2,:),'-r',  'LineWidth',2); hold on;
% plot(Epoch, 100*Accuracy(3,:),'-g',  'LineWidth',2); 
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'on', 'YGrid', 'on', 'LineWidth', 2);
% xlabel('Epoch','fontsize',24,'fontweight','bold','FontName','Times New Roman');
% set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel('Accuracy (%)','fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% legend({'Training', 'Validation', 'Testing'},'Location','southeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman')  


ConfMat_Norm =ConfMat./sum(ConfMat, 2)*100;

figure;
cm = confusionchart(ConfMat,{'Normal','Missing','Random', 'Spiky', 'Drift'},'RowSummary','row-normalized','ColumnSummary','column-normalized');
% cm = confusionchart(ConfMat,{'Drift','Spiky','Random', 'Missing', 'Normal'},'RowSummary','row-normalized','ColumnSummary','column-normalized');
% cm = confusionchart(ConfMat_Norm,{'Drift','Spiky','Random', 'Missing', 'Normal'}, 'RowSummary','row-normalized','ColumnSummary','column-normalized');
sortClasses(cm,'descending-diagonal')
% cm.Title = 'Sensor Type Classification';
% cm.RowSummary = 'row-normalized';
% cm.ColumnSummary = 'column-normalized';
% set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman')
set(gca,'FontSize',24,'FontName','Times New Roman')


%%

% figure
% cm1 = confusionmat(double(test_Y), double(y_hat_test));
% cm = confusionchart(cm1,{'Normal','Missing','Random', 'Jump', 'Trend'},'RowSummary','row-normalized','ColumnSummary','column-normalized');
% cm.Title = 'Sensor Type Classification';
% % cm.RowSummary = 'row-normalized';
% % cm.ColumnSummary = 'column-normalized';
% % set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% set(gca,'FontSize',24,'FontName','Times New Roman')
