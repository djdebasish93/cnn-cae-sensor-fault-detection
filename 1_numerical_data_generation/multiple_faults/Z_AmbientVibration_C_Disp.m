% -------------------------------------------------------------------------
% Part of the code for: D. Jana, J. Patil, S. Herkal, S. Nagarajaiah, L. Duenas-Osorio (2022).
% "CNN and Convolutional Autoencoder (CAE) based real-time sensor fault detection, localization, and correction"
% Mechanical Systems and Signal Processing. https://doi.org/10.1016/j.ymssp.2021.108723
% If you use this code, please cite the paper above. (MIT License)
% -------------------------------------------------------------------------
function [ Disp_pure,  Force_WGN, Ycal,Xcal] = Z_AmbientVibration_C_Disp( Dof_nos, Force_amp, Mass_global, Stiff_global, Damp_global, Time_step,Duration )

Time_series=(Time_step:Time_step:Duration)';        %time series
Nt=length(Time_series);

fs = 1/Time_step;
fc=20;
[b,a] = butter(6,fc/(fs/2));
% ff_new=filtfilt(b, a, ff);


%% Additional WGN
Force_WGN_pre=zeros(Nt,Dof_nos);
Force_WGN=zeros(Nt,Dof_nos);

for i=1:Dof_nos
%     rng('default');
    Force_WGN_pre(:,i)=Force_amp(i)*randn(Nt,1);
    Force_WGN(:,i) = filtfilt(b, a, Force_WGN_pre(:,i));
end

force(1,:)=0;
force(2:Nt+1,1)=Time_series;
force(2:Nt+1,2:Dof_nos+1)=Force_WGN;

Timecal=force(:,1);
Forcecal=force(:,2:end);

% State transition matrix
Acal=zeros(2*Dof_nos);
Acal(1:Dof_nos,Dof_nos+1:2*Dof_nos)=eye(Dof_nos);
Acal(Dof_nos+1:2*Dof_nos,1:Dof_nos)=-inv(Mass_global)*Stiff_global;
Acal(Dof_nos+1:2*Dof_nos,Dof_nos+1:2*Dof_nos)=-inv(Mass_global)*Damp_global;

   
% Excitation localization matrix 
Location=eye(Dof_nos); 
% Bcal=zeros(2*Dof_nos,1);
% Bcal(Dof_nos+1:2*Dof_nos)=inv(Mass_global)*Location;

Bcal=[zeros(Dof_nos); inv(Mass_global)*Location];


% initial condition
Initial_con=zeros(2*Dof_nos,1);   % initial conditions
 [Ycal,Xcal]=lsim(Acal,Bcal,Acal,Bcal,Forcecal,Timecal,Initial_con);
 
 % Acceleration response
Disp_pure=Xcal(:,1:Dof_nos);

end

