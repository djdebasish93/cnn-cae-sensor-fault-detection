% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
%% Here the training is done using one fault scenario, and testing is being done on the multi fault cases


%%

clc; clear; close all

%% This code is only for the missing data comparison


% FaultType = 1; % 1 means missing
% FaultType = 2; % 2 means outliers/jump
% FaultType = 3; % 3 means random
FaultType = 4; % 4 means trend


%% addressing one fault

load('DataSet_E_1Faulty.mat')
FaultSensorInfo_1_pre = MissingSensorInfor(FaultType, :, :);
FaultSensorInfo_1_pre2 = squeeze(FaultSensorInfo_1_pre);
FaultSensorInfo_1 = FaultSensorInfo_1_pre2(8001:9000)';
Normal1 = Normal(:,:,8001:9000);

if FaultType == 1
    Missing1_pre = Missing1(:,:,8001:9000);
elseif FaultType == 2
    FaultyData1_pre = Jump1(:,:,8001:9000);
elseif FaultType == 3
    FaultyData1_pre = Random1(:,:,8001:9000);
else
    FaultyData1_pre = Trend1(:,:,8001:9000);
end
    


clearvars MissingSensorInfor



%% first addressing two fault

load('DataSet_2Faults.mat')
FaultSensorInfo_2_pre = MissingSensorInfor(FaultType, :, :);
FaultSensorInfo_2 = squeeze(FaultSensorInfo_2_pre);
clearvars MissingSensorInfor

load('DataSet_3Faults.mat')
FaultSensorInfo_3_pre = MissingSensorInfor(FaultType, :, :);
FaultSensorInfo_3 = squeeze(FaultSensorInfo_3_pre);
clearvars MissingSensorInfor

% load('DataSet_4Faults.mat')
% FaultSensorInfo_4_pre = MissingSensorInfor(FaultType, :, :);
% FaultSensorInfo_4 = squeeze(FaultSensorInfo_4_pre);
% clearvars MissingSensorInfor

load('DataSet_4Faults_FullData.mat')
FaultSensorInfo_4_pre = MissingSensorInfor(FaultType, :, :);
FaultSensorInfo_4 = squeeze(FaultSensorInfo_4_pre);
clearvars MissingSensorInfor

load('DataSet_5Faults.mat')
FaultSensorInfo_5_pre = MissingSensorInfor(FaultType, :, :);
FaultSensorInfo_5 = squeeze(FaultSensorInfo_5_pre);
clearvars MissingSensorInfor

% load('DataSet_6Faults.mat')
% FaultSensorInfo_6_pre = MissingSensorInfor(FaultType, :, :);
% FaultSensorInfo_6 = squeeze(FaultSensorInfo_6_pre);
% clearvars MissingSensorInfor
% 
% load('DataSet_7Faults.mat')
% FaultSensorInfo_7_pre = MissingSensorInfor(FaultType, :, :);
% FaultSensorInfo_7 = squeeze(FaultSensorInfo_7_pre);
% clearvars MissingSensorInfor
% 
% load('DataSet_8Faults.mat')
% FaultSensorInfo_8_pre = MissingSensorInfor(FaultType, :, :);
% FaultSensorInfo_8 = squeeze(FaultSensorInfo_8_pre);
% clearvars MissingSensorInfor

% clearvars -except Normal2 Normal3 Normal4 Missing2 Missing3 Missing4 FaultSensorInfo_2 FaultSensorInfo_3 FaultSensorInfo_4

% clearvars -except Normal2 Normal3 Normal4 Normal5 Normal6 Normal7 Normal8 ...
%     Missing2 Missing3 Missing4 Missing5 Missing6 Missing7 Missing8 ... 
%     FaultSensorInfo_2 FaultSensorInfo_3 FaultSensorInfo_4 FaultSensorInfo_5 FaultSensorInfo_6 FaultSensorInfo_7 FaultSensorInfo_8


if FaultType == 1
    load('MultipleFaultyRecon_Missing_normalized.mat')
elseif FaultType == 2
    load('MultipleFaultyRecon_Jump_normalized.mat')
elseif FaultType == 3
    load('MultipleFaultyRecon_Random_normalized.mat')
else 
    load('MultipleFaultyRecon_Trend_normalized.mat')
end

clearvars -except Normal1 Normal2 Normal3 Normal4 Normal5 ...
    FaultSensorInfo_1 FaultSensorInfo_2 FaultSensorInfo_3 FaultSensorInfo_4 FaultSensorInfo_5...
    test_X_single_fault test_X_double_fault test_X_triple_fault test_X_quadraple_fault test_X_fiftuple_fault...
    data_std data_mean
    
    
    
    
    
    
    
    
%% Single Fault Error

test_X_single_fault1_pre = permute(test_X_single_fault, [2,3,1]);   
test_X_single_fault1 = test_X_single_fault1_pre(:,:,1:1000);
Normal1= Normal1(:,:,1:1000);

Ultimate_test_X_single_fault1 = Normal1;
for i=1:1000  
    Ultimate_test_X_single_fault1(:, FaultSensorInfo_1(i, :), i) = test_X_single_fault1(:, FaultSensorInfo_1(i, :), i);
end


Normal1 = Normal1.*data_std+data_mean;
Ultimate_test_X_single_fault1 = Ultimate_test_X_single_fault1.*data_std+data_mean;
Error_1Fault = Normal1-Ultimate_test_X_single_fault1;

figure(101)
for i=1:10
    subplot(5,2,i); plot(Normal1(:,i,1)); hold on; plot(Ultimate_test_X_single_fault1(:,i,1)); %hold on; plot(test_X_quadraple_fault4(:,i,1)); 
end

%% Double Fault Error

test_X_double_fault2 = permute(test_X_double_fault, [2,3,1]);   
Ultimate_test_X_double_fault2 = Normal2;
for i=1:1000  
    Ultimate_test_X_double_fault2(:, FaultSensorInfo_2(i, :), i) = test_X_double_fault2(:, FaultSensorInfo_2(i, :), i);
end

Normal2 = Normal2.*data_std+data_mean;
Ultimate_test_X_double_fault2 = Ultimate_test_X_double_fault2.*data_std+data_mean;


Error_2Fault = Normal2-Ultimate_test_X_double_fault2;

figure(102)
for i=1:10
    subplot(5,2,i); plot(Normal2(:,i,1)); hold on; plot(Ultimate_test_X_double_fault2(:,i,1)); %hold on; plot(test_X_quadraple_fault4(:,i,1)); 
end


%% Triple Fault Error
%  test_X is the output to the CAE (reconstructed)

test_X_triple_fault3 = permute(test_X_triple_fault, [2,3,1]);   
Ultimate_test_X_triple_fault3 = Normal3;
for i=1:1000  
    Ultimate_test_X_triple_fault3(:, FaultSensorInfo_3(i, :), i) = test_X_triple_fault3(:, FaultSensorInfo_3(i, :), i);
end

Normal3 = Normal3.*data_std+data_mean;
Ultimate_test_X_triple_fault3 = Ultimate_test_X_triple_fault3.*data_std+data_mean;

Error_3Fault = Normal3 - Ultimate_test_X_triple_fault3;

figure(103)
for i=1:10
    subplot(5,2,i); plot(Normal3(:,i,1)); hold on; plot(Ultimate_test_X_triple_fault3(:,i,1)); %hold on; plot(test_X_quadraple_fault4(:,i,1)); 
end

%% Quadraple Fault Error

test_X_quadraple_fault4_pre = permute(test_X_quadraple_fault, [2,3,1]);   
test_X_quadraple_fault4 = test_X_quadraple_fault4_pre(:,:,1:1000);
Normal4 = Normal4(:,:,1:1000);

Ultimate_test_X_quadraple_fault4 = Normal4;
for i=1:1000  
    Ultimate_test_X_quadraple_fault4(:, FaultSensorInfo_4(i, :), i) = test_X_quadraple_fault4(:, FaultSensorInfo_4(i, :), i);
end

Normal4 = Normal4.*data_std+data_mean;
Ultimate_test_X_quadraple_fault4 = Ultimate_test_X_quadraple_fault4.*data_std+data_mean;

Error_4Fault = Normal4 - Ultimate_test_X_quadraple_fault4;

figure(104)
for i=1:10
    subplot(5,2,i); plot(Normal4(:,i,1)); hold on; plot(Ultimate_test_X_quadraple_fault4(:,i,1)); %hold on; plot(test_X_quadraple_fault4(:,i,1)); 
end

%% Pentaple Fault Error

test_X_fiftuple_fault5 = permute(test_X_fiftuple_fault, [2,3,1]);   
Ultimate_test_X_fiftuple_fault5 = Normal5;
for i=1:1000  
    Ultimate_test_X_fiftuple_fault5(:, FaultSensorInfo_5(i, :), i) = test_X_fiftuple_fault5(:, FaultSensorInfo_5(i, :), i);
end

Normal5 = Normal5.*data_std+data_mean;
Ultimate_test_X_fiftuple_fault5 = Ultimate_test_X_fiftuple_fault5.*data_std+data_mean;
Error_5Fault = Normal5 - Ultimate_test_X_fiftuple_fault5;

figure(105)
for i=1:10
    subplot(5,2,i); plot(Normal5(:,i,1)); hold on; plot(Ultimate_test_X_fiftuple_fault5(:,i,1)); %hold on; plot(test_X_fiftuple_fault5(:,i,1)); 
end
    

%%

Error_1Fault_2D = reshape(permute(Error_1Fault, [1 3 2]), [], size(Error_1Fault, 2));
Error_2Fault_2D = reshape(permute(Error_2Fault, [1 3 2]), [], size(Error_2Fault, 2));
Error_3Fault_2D = reshape(permute(Error_3Fault, [1 3 2]), [], size(Error_3Fault, 2));
Error_4Fault_2D = reshape(permute(Error_4Fault, [1 3 2]), [], size(Error_4Fault, 2));
Error_5Fault_2D = reshape(permute(Error_5Fault, [1 3 2]), [], size(Error_5Fault, 2));

Normal1_2D = reshape(permute(Normal1, [1 3 2]), [], size(Normal1, 2));
Normal2_2D = reshape(permute(Normal2, [1 3 2]), [], size(Normal2, 2));
Normal3_2D = reshape(permute(Normal3, [1 3 2]), [], size(Normal3, 2));
Normal4_2D = reshape(permute(Normal4, [1 3 2]), [], size(Normal4, 2));
Normal5_2D = reshape(permute(Normal5, [1 3 2]), [], size(Normal5, 2));

FrobNorm_Errors = [norm(Error_1Fault_2D, 'fro')/norm(Normal1_2D, 'fro'); ... 
    norm(Error_2Fault_2D, 'fro')/norm(Normal2_2D, 'fro'); ... 
    norm(Error_3Fault_2D, 'fro')/norm(Normal3_2D, 'fro'); ... 
    norm(Error_4Fault_2D, 'fro')/norm(Normal4_2D, 'fro'); ... 
    norm(Error_5Fault_2D, 'fro')/norm(Normal5_2D, 'fro')].^2*100;

Norm2_Errors = [norm(Error_1Fault_2D, 2)/norm(Normal1_2D, 2); ... 
    norm(Error_2Fault_2D, 2)/norm(Normal2_2D, 2); ... 
    norm(Error_3Fault_2D, 2)/norm(Normal3_2D, 2); ... 
    norm(Error_4Fault_2D, 2)/norm(Normal4_2D, 2); ... 
    norm(Error_5Fault_2D, 2)/norm(Normal5_2D, 2)].^2*100;

ErrorTable = [FrobNorm_Errors, Norm2_Errors]



%%
% 
% 
% 
% load('MultipleFaultyRecon_Missing_normalized.mat')
% 
% 
% test_X_double_fault2 = permute(test_X_double_fault, [2,3,1]);   
% test_Y_double_fault2 = permute(test_Y_double_fault, [2,3,1]);   

% AA=Missing2-test_X_double_fault2;    %% test_X is the output to the CAE (reconstructed)
% BB = Missing2-test_Y_double_fault2;    % % test_Y is the output to the CAE (reconstructed)
% 
% CC = Normal2 - test_Y_double_fault2;   %%   test_Y_double_fault2 (is the actual one)
% DD = Normal2 - test_X_double_fault2;
% 
% % Test1 = sum(AA(:))
% % Test2 = sum(BB(:))
% 
% Test3 = sum(CC(:))
% Test4 = sum(DD(:))

%% One sensor Fault

% Input_General = Missing1;
% Normal_General = Normal1;
% Recon_Pre = test_X_single_fault1;
% Recon_Post = Ultimate_test_X_single_fault1;



%% Two sensor fault

% Input_General = Missing2;
% Normal_General = Normal2;
% Recon_Pre = test_X_double_fault2;
% Recon_Post = Ultimate_test_X_double_fault2;

%% Three sensor Fault

% Input_General = Missing3;
% Normal_General = Normal3;
% Recon_Pre = test_X_triple_fault3;
% Recon_Post = Ultimate_test_X_triple_fault3;


%% Four Sensor Fault

% Input_General = Missing4;
% Normal_General = Normal4;
% Recon_Pre = test_X_quadraple_fault4;
% Recon_Post = Ultimate_test_X_quadraple_fault4;

%% Five Sensor Fault

% Input_General = Missing5;
% Normal_General = Normal5;
% Recon_Pre = test_X_fiftuple_fault5;
% Recon_Post = Ultimate_test_X_fiftuple_fault5;


%% Plot to check (Generalized Plot)

% SensorName={'S_1', 'S_2', 'S_3', 'S_4', 'S_5','S_6','S_7','S_8','S_9','S_{10}'};
% 
% for i=1:10
% 
% SampleNoTest = 1;
% 
% figure(51);
% % figure('units','normalized','outerposition',[0 0 1 1], 'Color','w')
% subplot(5,2,i); plot(Input_General(:, i, 1), 'b',  'LineWidth',2);
% set(gca,'YTickLabel',[]);
% if i<9; set(gca,'XTickLabel',[]); end
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
% set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel(SensorName{i},'fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% % if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
% %  text( 0.5, 0.15, 'Missing at Sensor 7', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% if i==10; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% 
% 
% figure(52); subplot(5,2,i);  
% plot(Normal_General(:, i, SampleNoTest), 'b',  'LineWidth',2); hold on; plot(Recon_Pre(:, i, SampleNoTest), 'r',  'LineWidth',2);
% % plot(test_X2(:,i,4), 'k', 'LineWidth', 2); hold on; plot(test_Y2(:, i, 4), 'b',  'LineWidth',2); hold on; plot(Ultimate_y_hat2(:, i, 4), 'r',  'LineWidth',2);
% set(gca,'YTickLabel',[]);
% if i<7; set(gca,'XTickLabel',[]); end
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.015 .015] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
% set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel(SensorName{i},'fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% % if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
% %  text( 0.5, 0.15, 'Reconstruction (Time History)', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% if i==10; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% if i==2; legend({'Actual', 'Reconstructed'},'Orientation','horizontal','Location','northeast','FontSize',24,'fontweight','bold','FontName'   , 'Times New Roman'); end
% 
%     
% figure(53);
% % figure('units','normalized','outerposition',[0 0 1 1], 'Color','w')
% subplot(5,2,i); plot(Normal_General(:, i, 1), 'b',  'LineWidth',2); hold on; plot(Recon_Post(:, i, 1), 'r',  'LineWidth',2); 
% set(gca,'YTickLabel',[]);
% if i<9; set(gca,'XTickLabel',[]); end
% set(gca, 'Box', 'on', 'TickDir', 'in', 'TickLength', [.005 .005] , 'XMinorTick', 'off', 'YMinorTick', 'off', 'XGrid', 'off', 'YGrid', 'off', 'LineWidth', 2);
% set(gca,'FontSize',20,'fontweight','bold','FontName','Times New Roman','linewidth',1.5)
% ylabel(SensorName{i},'fontsize',20,'fontweight','bold','FontName'   , 'Times New Roman');
% % if i==1;  axes( 'Position', [0, 0.95, 1, 0.05] ) ; set( gca, 'Color', 'None', 'XColor', 'None', 'YColor', 'None' ) ;
% %  text( 0.5, 0.15, 'Missing at Sensor 7', 'FontSize', 24', 'FontWeight', 'Bold', 'FontName','Times New Roman','HorizontalAlignment', 'Center', 'VerticalAlignment', 'Bottom' ) ; end 
% if i==9; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% if i==10; xlabel('Time Sample','fontsize',20,'fontweight','bold','FontName','Times New Roman'); end
% 
% 
% 
% end
% 
% 























