% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
clc; clear; close all

load ablationstudyCNN_results.mat


test_loss = [test_loss_11_3;
                    test_loss_11_5;
                    test_loss_11_7;
                    test_loss_15_3;
                    test_loss_15_5;
                    test_loss_15_7;
                    test_loss_7_3;
                    test_loss_7_5;
                    test_loss_7_7];
                
val_loss = [val_loss_11_3;
                    val_loss_11_5;
                    val_loss_11_7;
                    val_loss_15_3;
                    val_loss_15_5;
                    val_loss_15_7;
                    val_loss_7_3;
                    val_loss_7_5;
                    val_loss_7_7];
                
train_loss = [train_loss_11_3;
                    train_loss_11_5;
                    train_loss_11_7;
                    train_loss_15_3;
                    train_loss_15_5;
                    train_loss_15_7;
                    train_loss_7_3;
                    train_loss_7_5;
                    train_loss_7_7];        
                
linetype = {'-b', 'r', '-k', '-m', '-y', '-g', '-c', '--b', '--r'};
                
figure;
for i=1:9
plot(val_loss(i, :),linetype{i} ,  'LineWidth',2);
hold on;
end

[train_loss(:, end), val_loss(:, end)]
                