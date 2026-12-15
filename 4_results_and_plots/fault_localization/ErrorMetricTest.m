% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
clc; clear; close all


%% Dealing with arrays
x=0:0.01:10;

y=sin(2*pi*1*x);

rng('default')
s = rng;
noise = randn(1,numel(x))*0.1;

Noisy_y = y+noise;

figure; plot(x,y); hold on; plot(x, Noisy_y)


%% 

ErrorType1 = norm(Noisy_y-y)/norm(y)*100    % this one we have used

ErrorType2 = norm(10*Noisy_y - 10*y)/norm(10*y)*100  % okay.. so what we have used that is scale invariant

MSE1 = norm(Noisy_y-y)^2/norm(y)^2*100

MAPE = sum(abs((Noisy_y-y)./y))*100/numel(y)

%% Now dealing with Matrices








