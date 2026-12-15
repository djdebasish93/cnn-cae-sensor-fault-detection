% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
clc; clear; close all;

%% Loading main data (before training)

load DataSet_E_1Faulty.mat


A = Normal(:,1:5,1:10);

C = permute(A,[1 3 2]);
C = reshape(C, [],size(A,2),1);

% introduce missing fault

D = C;
D(501:700, 4) = zeros(200,1);

D(801:1000, 2) = 1*randn(200,1);

    spikyness=ceil(rand*200);
    RandpermInt=randperm(200, spikyness);
        SuddenJumps=D(1101:1300, 3);
    SuddenJumps(RandpermInt, 1)=SuddenJumps(RandpermInt, 1)*rand*4;

    D(1101:1300, 3) = SuddenJumps;
    
        interceptRandom=rand*2-1;   % the intercept and the slopes will be in between -1 and  1 for sure.
    MaxData=mean(max(abs(D(1401:1600, 4))));
%     slopeRandom=MaxData*(0.1*2-1)/200*10;
    StLine=-0.02+0.02*(1:200)';
    TrendyNoise=D(1401:1600, 4);
    TrendyNoise(:, 1)=TrendyNoise(:, 1)+StLine;
    
    D(1401:1600, 4) = TrendyNoise(:, 1)

Combo = [D, C];

SensorName={'S_1', 'S_2', 'S_3', 'S_4', 'S_5','S_1', 'S_2', 'S_3', 'S_4', 'S_5'};

for i=1:10
figure(11);
% figure('units','normalized','outerposition',[0 0 1 1], 'Color','w')
 subplot(10,1,i); plot(Combo(:, i), 'b',  'LineWidth',2);
set(gca,'YTickLabel',[]);
set(gca,'XTickLabel',[])
set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.000 .000] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
set(gca,'FontSize',24,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
ylabel(SensorName{i},'fontsize',24,'fontweight','bold','FontName'   , 'Times New Roman');
% ylim([-0.5 0.5])
% if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
%  text( 0.5, 0.15, 'Missing at Sensor 7', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% if i==10; xlabel('Time Sample','fontsize',28,'fontweight','bold','FontName','Times New Roman'); end
% if i==1; title('(a) Input','fontsize',28,'fontweight','bold','FontName','Times New Roman'); end

end