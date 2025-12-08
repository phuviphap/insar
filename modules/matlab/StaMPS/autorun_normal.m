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

% Read JSON file and return as struct
function json_data = read_json_file(filename)
    % Check if file exists
    if ~exist(filename, 'file')
        error('JSON file not found: %s', filename);
    end
    
    % Read file content
    fid = fopen(filename, 'r');
    if fid == -1
        error('Cannot open JSON file: %s', filename);
    end
    
    json_text = fread(fid, '*char')';
    fclose(fid);
    
    % Parse JSON (MATLAB R2016b+ has jsondecode)
    try
        if exist('jsondecode', 'builtin') || exist('jsondecode', 'file')
            json_data = jsondecode(json_text);
        else
            % Fallback: try to use a simple parser for basic JSON
            error('jsondecode not available. Please use MATLAB R2016b or later, or install a JSON parser.');
        end
    catch ME
        error('Failed to parse JSON file %s: %s', filename, ME.message);
    end
end

% Load parameters from in.json and apply them using setparm
function load_params_from_json(in_json_path)
    try
        fprintf('Reading parameters from: %s\n', in_json_path);
        json_data = read_json_file(in_json_path);
        
        % Map JSON parameters to setparm calls
        % Numeric parameters
        if isfield(json_data, 'max_topo_err')
            setparm('max_topo_err', json_data.max_topo_err);
            fprintf('  -> Set max_topo_err = %g\n', json_data.max_topo_err);
        end
        
        if isfield(json_data, 'gamma_change_convergence')
            setparm('gamma_change_convergence', json_data.gamma_change_convergence);
            fprintf('  -> Set gamma_change_convergence = %g\n', json_data.gamma_change_convergence);
        end
        
        if isfield(json_data, 'filter_grid_size')
            setparm('filter_grid_size', json_data.filter_grid_size);
            fprintf('  -> Set filter_grid_size = %g\n', json_data.filter_grid_size);
        end
        
        if isfield(json_data, 'percent_rand')
            setparm('percent_rand', json_data.percent_rand);
            fprintf('  -> Set percent_rand = %g\n', json_data.percent_rand);
        end
        
        if isfield(json_data, 'merge_resample_size')
            setparm('merge_resample_size', json_data.merge_resample_size);
            fprintf('  -> Set merge_resample_size = %g\n', json_data.merge_resample_size);
        end
        
        if isfield(json_data, 'unwrap_grid_size')
            setparm('unwrap_grid_size', json_data.unwrap_grid_size);
            fprintf('  -> Set unwrap_grid_size = %g\n', json_data.unwrap_grid_size);
        end
        
        if isfield(json_data, 'unwrap_time_win')
            setparm('unwrap_time_win', json_data.unwrap_time_win);
            fprintf('  -> Set unwrap_time_win = %g\n', json_data.unwrap_time_win);
        end
        
        if isfield(json_data, 'unwrap_gold_n_win')
            setparm('unwrap_gold_n_win', json_data.unwrap_gold_n_win);
            fprintf('  -> Set unwrap_gold_n_win = %g\n', json_data.unwrap_gold_n_win);
        end
        
        if isfield(json_data, 'scn_time_win')
            setparm('scn_time_win', json_data.scn_time_win);
            fprintf('  -> Set scn_time_win = %g\n', json_data.scn_time_win);
        end
        
        % Check for n_cores in computing_resources or directly
        if isfield(json_data, 'computing_resources') && isfield(json_data.computing_resources, 'cpu')
            setparm('n_cores', json_data.computing_resources.cpu);
            fprintf('  -> Set n_cores = %g\n', json_data.computing_resources.cpu);
        elseif isfield(json_data, 'n_cores')
            setparm('n_cores', json_data.n_cores);
            fprintf('  -> Set n_cores = %g\n', json_data.n_cores);
        end
        
        % Check for plot_scatterer_size
        if isfield(json_data, 'plot_scatterer_size')
            setparm('plot_scatterer_size', json_data.plot_scatterer_size);
            fprintf('  -> Set plot_scatterer_size = %g\n', json_data.plot_scatterer_size);
        end
        
        % String parameters (flags)
        if isfield(json_data, 'select_method')
            setparm('select_method', json_data.select_method);
            fprintf('  -> Set select_method = %s\n', json_data.select_method);
        end
        
        if isfield(json_data, 'quick_est_gamma_flag')
            setparm('quick_est_gamma_flag', json_data.quick_est_gamma_flag);
            fprintf('  -> Set quick_est_gamma_flag = %s\n', json_data.quick_est_gamma_flag);
        end
        
        if isfield(json_data, 'reest_gamma_flag')
            setparm('select_reest_gamma_flag', json_data.reest_gamma_flag);
            fprintf('  -> Set select_reest_gamma_flag = %s\n', json_data.reest_gamma_flag);
        end
        
        if isfield(json_data, 'weed_zero_elevation')
            setparm('weed_zero_elevation', json_data.weed_zero_elevation);
            fprintf('  -> Set weed_zero_elevation = %s\n', json_data.weed_zero_elevation);
        end
        
        if isfield(json_data, 'weed_neighbours')
            setparm('weed_neighbours', json_data.weed_neighbours);
            fprintf('  -> Set weed_neighbours = %s\n', json_data.weed_neighbours);
        end
        
        if isfield(json_data, 'scla_deramp')
            setparm('scla_deramp', json_data.scla_deramp);
            fprintf('  -> Set scla_deramp = %s\n', json_data.scla_deramp);
        end
        
        if isfield(json_data, 'subtr_tropo')
            setparm('subtr_tropo', json_data.subtr_tropo);
            fprintf('  -> Set subtr_tropo = %s\n', json_data.subtr_tropo);
        end
        
        fprintf('Parameters loaded from in.json successfully.\n');
    catch ME
        warning('Failed to load parameters from in.json: %s', ME.message);
    end
end

% Apply pre-loaded JSON parameters (helper function)
function apply_json_params(json_data)
    % This is a simplified version that uses the same logic as load_params_from_json
    % but works with an already-parsed struct
    try
        % Numeric parameters
        if isfield(json_data, 'max_topo_err')
            setparm('max_topo_err', json_data.max_topo_err);
        end
        if isfield(json_data, 'gamma_change_convergence')
            setparm('gamma_change_convergence', json_data.gamma_change_convergence);
        end
        if isfield(json_data, 'filter_grid_size')
            setparm('filter_grid_size', json_data.filter_grid_size);
        end
        if isfield(json_data, 'percent_rand')
            setparm('percent_rand', json_data.percent_rand);
        end
        if isfield(json_data, 'merge_resample_size')
            setparm('merge_resample_size', json_data.merge_resample_size);
        end
        if isfield(json_data, 'unwrap_grid_size')
            setparm('unwrap_grid_size', json_data.unwrap_grid_size);
        end
        if isfield(json_data, 'unwrap_time_win')
            setparm('unwrap_time_win', json_data.unwrap_time_win);
        end
        if isfield(json_data, 'unwrap_gold_n_win')
            setparm('unwrap_gold_n_win', json_data.unwrap_gold_n_win);
        end
        if isfield(json_data, 'scn_time_win')
            setparm('scn_time_win', json_data.scn_time_win);
        end
        if isfield(json_data, 'computing_resources') && isfield(json_data.computing_resources, 'cpu')
            setparm('n_cores', json_data.computing_resources.cpu);
        elseif isfield(json_data, 'n_cores')
            setparm('n_cores', json_data.n_cores);
        end
        if isfield(json_data, 'plot_scatterer_size')
            setparm('plot_scatterer_size', json_data.plot_scatterer_size);
        end
        
        % String parameters
        if isfield(json_data, 'select_method')
            setparm('select_method', json_data.select_method);
        end
        if isfield(json_data, 'quick_est_gamma_flag')
            setparm('quick_est_gamma_flag', json_data.quick_est_gamma_flag);
        end
        if isfield(json_data, 'reest_gamma_flag')
            setparm('select_reest_gamma_flag', json_data.reest_gamma_flag);
        end
        if isfield(json_data, 'weed_zero_elevation')
            setparm('weed_zero_elevation', json_data.weed_zero_elevation);
        end
        if isfield(json_data, 'weed_neighbours')
            setparm('weed_neighbours', json_data.weed_neighbours);
        end
        if isfield(json_data, 'scla_deramp')
            setparm('scla_deramp', json_data.scla_deramp);
        end
        if isfield(json_data, 'subtr_tropo')
            setparm('subtr_tropo', json_data.subtr_tropo);
        end
    catch ME
        warning('Failed to apply JSON parameters: %s', ME.message);
    end
end

% Running StaMPS
function process_patch_folders(current_result, in_json_path, json_params)
    % Load parameters from in.json if provided
    if nargin > 1 && ~isempty(in_json_path) && exist(in_json_path, 'file')
        load_params_from_json(in_json_path);
    elseif nargin > 2 && ~isempty(json_params)
        % Use pre-loaded JSON parameters
        apply_json_params(json_params);
    end
    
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
            % Set defaults only if not already set from JSON
            try
                getparm('n_cores');
            catch
                setparm('n_cores', 30);
            end
            try
                getparm('plot_scatterer_size');
            catch
                setparm('plot_scatterer_size', 30);
            end
            stamps(1,1);
            ps_info();
            fprintf("\n")
            % Stamps 2:
            fprintf("Step 2: Calculate coherence\n");
            try
                getparm('max_topo_err');
            catch
                setparm('max_topo_err', 10);
            end
            try
                getparm('gamma_change_convergence');
            catch
                setparm('gamma_change_convergence', 0.005);
            end
            try
                getparm('filter_grid_size');
            catch
                setparm('filter_grid_size', 50);
            end
            stamps(2,2);
            fprintf('\n');
            % Stamps 3:
            fprintf("Step 3: Select PS\n");
            try
                getparm('select_method');
            catch
                setparm('select_method', 'PERCENT');
            end
            try
                getparm('percent_rand');
            catch
                setparm('percent_rand', 80);
            end
            stamps(3,3);
            fprintf('\n');
            % Stamps 4:
            fprintf("Step 4: Weed PS\n");
            try
                getparm('weed_zero_elevation');
            catch
                setparm('weed_zero_elevation', 'n');
            end
            try
                getparm('weed_neighbours');
            catch
                setparm('weed_neighbours', 'n');
            end
            stamps(4,4);
            fprintf('\n');
            % Stamps 5:
            fprintf("Step 5: Phase correction\n");
            try
                getparm('merge_resample_size');
            catch
                setparm('merge_resample_size', 10);
            end
            stamps(5,5, 'y');
            fprintf('\n');
            fprintf('Step 6: Phase unwrapping');
            try
                getparm('unwrap_time_win');
            catch
                setparm('unwrap_time_win', 24);
            end
            try
                getparm('unwrap_gold_n_win');
            catch
                setparm('unwrap_gold_n_win', 8);
            end
            try
                getparm('unwrap_grid_size');
            catch
                setparm('unwrap_grid_size', 10);
            end
            stamps(6,6, 'y');
            fprintf('\n');
            % Stamps 7:
            aps_linear();
            fprintf("Step 7: Phase unwrapping correction\n");
            try
                getparm('scla_deramp');
            catch
                setparm('scla_deramp', 'y');
            end
            stamps(7, 7, 'y');
            stamps(6, 6, 'y');
            stamps(7, 7, 'y');
            fprintf('\n');
            % Stamps 8:
            fprintf("Step 8: Atmospheric correction\n");
            try
                getparm('scn_time_win');
            catch
                setparm('scn_time_win', 30);
            end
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
    
    % Find in.json file (try multiple locations)
    in_json_path = '';
    possible_paths = {'../../../in.json', '../../in.json', '../in.json', './in.json'};
    for i = 1:length(possible_paths)
        if exist(possible_paths{i}, 'file')
            in_json_path = possible_paths{i};
            break;
        end
    end
    
    % If not found in relative paths, try absolute path from project root
    if isempty(in_json_path)
        [project_root, ~, ~] = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
        abs_in_json = fullfile(project_root, 'in.json');
        if exist(abs_in_json, 'file')
            in_json_path = abs_in_json;
        end
    end
    
    % Load JSON parameters once at the start
    json_params = struct();
    if ~isempty(in_json_path)
        fprintf('Found in.json at: %s\n', in_json_path);
        try
            json_params = read_json_file(in_json_path);
            fprintf('Successfully loaded parameters from in.json\n');
        catch ME
            warning('Failed to load in.json: %s. Using default parameters.', ME.message);
        end
    else
        warning('in.json not found. Using default parameters.');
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
        process_patch_folders(current_result, in_json_path, json_params);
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
                process_patch_folders(part_path, in_json_path, json_params);
                chdir(current_result);
            end
        else
            % No PART folders, process PATCH folders directly in current_result
            fprintf('No PART folders found, processing PATCH folders directly...\n');
            process_patch_folders(current_result, in_json_path, json_params);
        end
    end

catch ME
    fprintf(ME.message);
    exit();
end