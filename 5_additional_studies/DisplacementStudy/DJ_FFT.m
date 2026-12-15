% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
function [f,P1] = DJ_FFT(ResponseHistory, fs)

nF=numel(ResponseHistory);
Y = fft(ResponseHistory);

P2 = abs(Y/nF);
P1 = P2(1:nF/2+1);
P1(2:end-1) = 2*P1(2:end-1);

f = fs*(0:(nF/2))/nF;

end

