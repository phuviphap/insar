% Read project config file
function value = read_conf_value(filename)
    % Open the file for reading
    fid = fopen(filename, 'r');
    if fid == -1
        error('Cannot open the file: %s', filename);
    end
    
    % Read the file line by line
    value = '';
    while ~feof(fid)
        line = fgetl(fid);
        % Check if line is valid (not -1 which indicates end of file or error)
        if ischar(line) && ~isempty(line) && startsWith(line, 'CURRENT_RESULT')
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
        warning('CURRENT_RESULT not found in the file: %s', filename);
    else
        fprintf('Extracted value: %s\n', value);
    end
end

% Running StaMPS
function process_patch_folders(current_result)
    % Get list of all folders in the current directory
    files = dir();
    folders = files([files.isdir]);

    % Loop through each folder that contains 'PATCH_' in its name
    for i = 1:length(folders)
        folder_name = folders(i).name;
        if contains(folder_name, 'PATCH_')
            chdir(strcat(current_result, '/', folder_name))
            fprintf('Processing folder: %s\n', folder_name);
            % Stamps 1:
            fprintf("Step 1: Load initial gamma\n");
            getparm();
            setparm('n_cores', 30);
            setparm('plot_scatterer_size', 30);
            stamps(1,1);
            ps_info();
            fprintf("\n")
            % Stamps 2:
            fprintf("Step 2: Calculate coherence\n");
            setparm('max_topo_err', 10)
            setparm('gamma_change_convergence', 0.005);
            setparm('filter_grid_size', 50);
            stamps(2,2);
            fprintf('\n');
            % Stamps 3:
            fprintf("Step 3: Select PS\n");
            setparm('select_method', 'PERCENT');
            setparm('percent_rand', 80);
            stamps(3,3);
            fprintf('\n');
            % Stamps 4:
            fprintf("Step 4: Weed PS\n");
            setparm('weed_zero_elevation', 'n');
            setparm('weed_neighbours', 'n');
            stamps(4,4);
            fprintf('\n');
            % Stamps 5:
            fprintf("Step 5: Phase correction\n");
            setparm('merge_resample_size', 10);
            stamps(5,5, 'y');
            fprintf('\n');
            fprintf('Step 6: Phase unwrapping');
            setparm('unwrap_time_win', 24);
            setparm('unwrap_gold_n_win', 8);
            setparm('unwrap_grid_size', 10);
            stamps(6,6, 'y');
            fprintf('\n');
            % Stamps 7:
            aps_linear();
            fprintf("Step 7: Phase unwrapping correction\n");
            setparm('scla_deramp', 'y');
            stamps(7, 7, 'y');
            stamps(6, 6, 'y');
            stamps(7, 7, 'y');
            fprintf('\n');
            % Stamps 8:
            fprintf("Step 8: Atmospheric correction\n");
            setparm('scn_time_win', 30);
            stamps(8,8, 'y');
            fprintf('\n');
            % Export to csv
            fprintf("Exporting results...");
            chdir(current_result);
        end
    end
end

try
    clear();
    % Use absolute path if provided, otherwise use relative path
    if exist('project_conf_path', 'var')
        project_conf_file = project_conf_path;
    else
        project_conf_file = '../../../config/project.conf';
    end
    
    % Check if file exists before trying to read it
    if ~exist(project_conf_file, 'file')
        error('project.conf file not found at: %s', project_conf_file);
    end
    
    fprintf('Reading project.conf from: %s\n', project_conf_file);
    current_result = read_conf_value(project_conf_file);
    
    if isempty(current_result)
        error('CURRENT_RESULT not found in project.conf file: %s', project_conf_file);
    end
    
    fprintf('Changing to directory: %s\n', current_result);
    chdir(current_result);

    % Change priority of StaMPS and TRAIN modules
    stamps_folder = '../../modules/matlab/StaMPS/matlab';
    train_folder = '../../modules/matlab/TRAIN/matlab';

    % Remove both folders if they exist
    if contains(path, train_folder)
        rmpath(train_folder);
    end
    if contains(path, stamps_folder)
        rmpath(stamps_folder);
    end

    % Add StaMPS folder to the top of the path
    addpath(stamps_folder, '-begin');

    % Add TRAIN folder after StaMPS (lower priority)
    addpath(train_folder, '-end');

    % Check if current_result contains PART (specific PART folder)
    if contains(current_result, 'PART')
        % current_result points to a specific PART folder, process PATCH folders within it
        fprintf('Current result points to PART folder: %s\n', current_result);
        fprintf('Processing PATCH folders within this PART...\n');
        process_patch_folders(current_result);
    else
        % current_result points to main results folder, check for PART folders
        files = dir();
        folders = files([files.isdir]);
        part_folders = folders(contains({folders.name}, 'PART_'));

        if ~isempty(part_folders)
            % Process each PART folder containing PATCH folders
            fprintf('Found PART folders in main results directory, processing each PART...\n');
            for p = 1:length(part_folders)
                part_name = part_folders(p).name;
                part_path = fullfile(current_result, part_name);
                fprintf('Processing PART: %s\n', part_name);

                % Change to PART directory and process PATCH folders within it
                chdir(part_path);
                process_patch_folders(part_path);
                chdir(current_result);
            end
        else
            % No PART folders, process PATCH folders directly in current_result
            fprintf('No PART folders found, processing PATCH folders directly...\n');
            process_patch_folders(current_result);
        end
    end

catch ME
    fprintf(ME.message);
    exit();
end