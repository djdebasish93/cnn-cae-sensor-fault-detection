% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
function [ NormalizedMS ] = O_UnitNormMS( WhichModes, ModeShape)
%UNTITLED9 Summary of this function goes here
%   Detailed explanation goes here
TotalModes=numel(WhichModes);
 Dof_nos=size(ModeShape,1);
 NormalizedMS=zeros(Dof_nos,TotalModes);
for i=1:TotalModes
    NormalizedMS(:,i)=ModeShape(1:Dof_nos,WhichModes(i))./max(abs(ModeShape(1:Dof_nos,WhichModes(i))));
end    

end

