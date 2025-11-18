% Main program for PSDSInSAR and ComSAR processing

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
%   This file is part of TomoSAR.
%
%   TomoSAR is distributed in the hope that it will be useful,
%   but without warranty of any kind; without even the implied 
%   warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. 
%   See the Apache License for more details.
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% Author : Dinh Ho Tong Minh (INRAE) and Yen Nhi Ngo, Jan. 2022 
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function value = read_conf_value(filename, key)
    % Open the file for reading
    fid = fopen(filename, 'r');
    if fid == -1
        error('Cannot open the file.');
    end
    
    % Read the file line by line
    value = '';
    while ~feof(fid)
        line = fgetl(fid);
        if startsWith(line, key)
            parts = strsplit(line, '=');
            if numel(parts) > 1
                value = strtrim(parts{2}); % Trim spaces from the value
                break; % Stop after finding the first match
            end
        end
    end
    
    % Close the file
    fclose(fid);
    
    % Display the extracted value
    if isempty(value)
        WARNING('CURRENT_RESULT not found in the file.');
    else
        fprintf('Extracted value: %s\n', value);
    end
end

InSAR_path = read_conf_value('../../../../config/project.conf', 'CURRENT_RESULT');


%Parameters load
Parameter_input


if ~exist(fullfile(InSAR_path, 'tomo', 'shp.mat'), 'file')
   % SHP family selection 
   SHP = SHP_SelPoint(abs(slcstack.datastack),CalWin,Alpha);
  save(fullfile(InSAR_path, 'tomo', 'shp.mat'), 'SHP');
  fprintf('SHP structure saved to shp.mat\n');
else
  load(fullfile(InSAR_path, 'tomo', 'shp.mat'), 'SHP');
  fprintf('SHP structure loaded from shp.mat\n');
end

if ComSAR_flag
    % ComSAR is friendly Big Data processing
    % Compressed version 
    ComSAR_estimator(slcstack.datastack,slcstack.filename,...
        interfstack.datastack,interfstack.filename, SHP, InSAR_path, BroNumthre, ...
          Cohthre, miniStackSize, Cohthre_slc_filt, Unified_flag, InSAR_processor)                  
else

    coh_file = fullfile(InSAR_path, 'tomo', 'coh.mat');

    if exist(coh_file,'file')
        % Load existing results
        load(coh_file,'Coh','reference_ind');
        Coh_matrix = Coh;  % for consistency with later code
        disp('Loaded existing coh.mat');
    else
        % Compute and save new results
        [Coh_matrix, reference_ind] = Intf_cov(abs(slcstack.datastack), ...
            slcstack.filename, interfstack.datastack, interfstack.filename, SHP, InSAR_path);
    end

    %NoCompressed version
    PSDSInSAR_estimator(Coh_matrix, slcstack.datastack,slcstack.filename, ...
        interfstack.datastack, interfstack.filename, SHP, reference_ind, ...
            InSAR_path, BroNumthre, Cohthre, Cohthre_slc_filt, InSAR_processor)
end
