% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
clc; clear; close all

load DataSet_C.mat

PlotNos = 1;

NormalPlot=Normal(:,:,PlotNos);
MissingPlot=Missing(:,:,PlotNos);
JumpPlot=Jump(:,:,PlotNos);
RandomPlot=Random(:,:,PlotNos);
TrendPlot=Trend(:,:,PlotNos);
MissingInfo=MissingSensorInfor(:,PlotNos);


for i=1:10
    figure(1); subplot(5,2,i); plot(NormalPlot(:, i), 'b'); 
    figure(2); subplot(5,2,i); plot(MissingPlot(:, i), 'b'); 
    figure(3); subplot(5,2,i); plot(JumpPlot(:, i), 'b'); 
    figure(4); subplot(5,2,i); plot(RandomPlot(:, i), 'b'); 
    figure(5); subplot(5,2,i); plot(TrendPlot(:, i), 'b'); 
end

figure
subplot(221); plot(NormalPlot(:, MissingInfo(1)), 'b',  'LineWidth',2); hold on; plot(MissingPlot(:, MissingInfo(1)), 'r',  'LineWidth',2); 
set(gca,'YTickLabel',[]); set(gca,'XTickLabel',[]);
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'on', 'YGrid', 'on', 'LineWidth', 2);
% xlabel('Time Sample','fontsize',22,'fontweight','bold','FontName','Times New Roman');
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel('Acceleration (m/s^2)','fontsize',22,'fontweight','bold','FontName'   , 'Times New Roman');
legend({'No Fault', 'Missing'},'Location','northeast','FontSize',20,'fontweight','bold','FontName'   , 'Times New Roman') 
 title('(a) Missing','fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');

subplot(222); plot(NormalPlot(:, MissingInfo(2)), 'b',  'LineWidth',2); hold on; plot(JumpPlot(:, MissingInfo(2)), 'r',  'LineWidth',2); 
set(gca,'YTickLabel',[]); set(gca,'XTickLabel',[]);
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'on', 'YGrid', 'on', 'LineWidth', 2);
% xlabel('Time Sample','fontsize',22,'fontweight','bold','FontName','Times New Roman');
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel('Acceleration (m/s^2)','fontsize',22,'fontweight','bold','FontName'   , 'Times New Roman');
legend({'No Fault', 'Spiky'},'Location','northeast','FontSize',20,'fontweight','bold','FontName'   , 'Times New Roman') 
 title('(b) Spiky','fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');

subplot(223); plot(NormalPlot(:, MissingInfo(3)), 'b',  'LineWidth',2); hold on; plot(RandomPlot(:, MissingInfo(3)), 'r',  'LineWidth',2); 
set(gca,'YTickLabel',[]);
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'on', 'YGrid', 'on', 'LineWidth', 2);
xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman');
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel('Acceleration (m/s^2)','fontsize',22,'fontweight','bold','FontName'   , 'Times New Roman');
legend({'No Fault', 'Random'},'Location','northeast','FontSize',20,'fontweight','bold','FontName'   , 'Times New Roman') 
 title('(c) Random','fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');

subplot(224); plot(NormalPlot(:, MissingInfo(4)), 'b',  'LineWidth',2); hold on; plot(TrendPlot(:, MissingInfo(4)), 'r',  'LineWidth',2); 
set(gca,'YTickLabel',[]);
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'on', 'YGrid', 'on', 'LineWidth', 2);
xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman');
set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel('Acceleration (m/s^2)','fontsize',22,'fontweight','bold','FontName'   , 'Times New Roman');
legend({'No Fault', 'Drift'},'Location','northeast','FontSize',20,'fontweight','bold','FontName'   , 'Times New Roman') 
 title('(d) Drift','fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');







