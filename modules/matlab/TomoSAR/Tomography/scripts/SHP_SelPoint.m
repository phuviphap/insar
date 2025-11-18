function [SHP] = SHP_SelPoint(mlistack, CalWin, Alpha)
%
%   Inputs:
%   - mlistack: A height by width by page matrix
%   - CalWin:   Fixed boxcar window size
%   - Alpha:    A value between 0 and 1 specifying the
%               significance level. Default is 0.05 for 5% significance.
%   Outputs:
%   - SHP.PixelInd: A CalWin(1)*CalWin(2) by size(mlistack,1)*size(mlistack,2) array with elements of type logical, containing a SHPs set per pixel 
%   - SHP.BroNum:   The SHP number per pixel (reference pixel is not included) 
%   - SHP.CalWin:   Fixed boxcar window size
%
%   Parallelized version: loops replaced with parfor (falls back to serial if no pool).
%
%   Author:  Mi JIANG, Hohai University

tic;

if nargin < 3
    Alpha = 0.05;
end

if nargin < 2
    CalWin = [15 15];
end

if nargin < 1
    help SHP_SelPoint
    return;
end

if length(size(mlistack)) ~= 3
    error('Please input 3D matrix...');
end

[nlines, nwidths, npages] = size(mlistack);
mlistack = single(mlistack);

% Parameter prepare:
RadiusRow = (CalWin(1)-1)/2;
RadiusCol = (CalWin(2)-1)/2;
InitRow   = (CalWin(1)+1)/2; % InitRow is CenterRow
InitCol   = (CalWin(2)+1)/2; % InitCol is CenterCol

% Edge mirror-image
mlistack = padarray(mlistack,[RadiusRow RadiusCol],'symmetric');
meanmli = mean(mlistack,3);
[nlines_EP, nwidths_EP] = size(meanmli);

% Output allocation
all = nlines * nwidths;
PixelInd_local = false(CalWin(1)*CalWin(2), all);

% ---- Parallel SHP estimation ----
fprintf('SHP_SelPoint: estimating %d pixels...\n', all);

useParallel = ~isempty(gcp('nocreate')); % true if parpool is active

if useParallel
    % ---- Parallel mode ----
    parfor idx = 1:all
        kk = mod(idx-1, nwidths) + InitCol;
        ll = floor((idx-1)/nwidths) + InitRow;

        Matrix = mlistack(ll-RadiusRow:ll+RadiusRow, kk-RadiusCol:kk+RadiusCol, :);
        Ref    = Matrix(InitRow, InitCol, :);

        % fastest two-Sample test: Baumgartner - Weiß - Schindler algorithm 
        T = BWStest(repmat(Ref(:),[1,CalWin(1)*CalWin(2)]) , ...
                    reshape(Matrix,[CalWin(1)*CalWin(2), npages])', Alpha);

        SeedPoint = reshape(~T, [CalWin(1), CalWin(2)]);
        LL = bwlabel(SeedPoint);

        PixelInd_local(:,idx) = (LL(:) == LL(InitRow,InitCol));
    end
else
    % ---- Serial fallback ----
    num = 1;
    all_step = floor(all/10);
    p = 1;
    for kk = InitCol:nwidths_EP-RadiusCol
        for ll = InitRow:nlines_EP-RadiusRow
            Matrix = mlistack(ll-RadiusRow:ll+RadiusRow, kk-RadiusCol:kk+RadiusCol, :);
            Ref    = Matrix(InitRow, InitCol, :);

            T = BWStest(repmat(Ref(:),[1,CalWin(1)*CalWin(2)]) , ...
                        reshape(Matrix,[CalWin(1)*CalWin(2), npages])', Alpha);

            SeedPoint = reshape(~T, [CalWin(1), CalWin(2)]);
            LL = bwlabel(SeedPoint);

            PixelInd_local(:,num) = (LL(:) == LL(InitRow,InitCol));

            if num == all_step * p
                disp(['SHP family progress: ', num2str(10*p), '%']);
                p = p + 1;
            end
            num = num + 1;
        end
    end
end

% Assign results
SHP.PixelInd = PixelInd_local;

% SHPs map            
SHP.BroNum = sum(SHP.PixelInd,1);
SHP.BroNum = reshape(SHP.BroNum(:), [nlines, nwidths]);
SHP.BroNum = single(SHP.BroNum - 1);          
SHP.CalWin = CalWin;            

t = toc;
disp(['SHP_SelPoint completed in ', num2str(t/60), ' minute(s).']);
disp('Done!');
end
