function [Coh, reference_ind] = Intf_cov(mlistack,mlilist,infstack,inflist,SHP, InSAR_path)
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    %
    %   Parallelized version with parfor (jj,kk loop flattened).
    %
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    
    [nlines,nwidths,npages]=size(infstack);
    
    % normalize 
    infstack(infstack~=0) = infstack(infstack~=0)./abs(infstack(infstack~=0));
    
    [~,idx]=ismember(inflist,mlilist);
    reference_ind = idx(1);
    
    if reference_ind > 1
        temp(:,:,[1:reference_ind-1,reference_ind+1:npages+1]) = infstack;
        temp(:,:,reference_ind) = abs(mlistack(:,:,reference_ind-1));
    else
        temp(:,:,1) = abs(mlistack(:,:,1));
        temp(:,:,[2:npages+1]) = infstack;
    end   
    infstack = temp; clear temp
    
    CalWin = SHP.CalWin;
    RadiusRow=(CalWin(1)-1)/2;
    RadiusCol=(CalWin(2)-1)/2;   
    
    tic
    %Coherence matrix estimate
    Coh=zeros(npages+1,npages+1,nlines,nwidths,'single');
    
    for ii=1:npages+1
        m1_intial = mlistack(:,:,ii);
        for ss = ii+1:npages+1           
            m2_intial = mlistack(:,:,ss);          
            Dphi = exp(1i*(angle(infstack(:,:,ii).*conj(infstack(:,:,ss)))));
            Intf= sqrt(m1_intial.*m2_intial).*Dphi;
    
            %Edge process
            m1 = padarray(m1_intial,[RadiusRow RadiusCol],'symmetric');
            m2 = padarray(m2_intial,[RadiusRow RadiusCol],'symmetric');
            Intf= padarray(Intf,[RadiusRow RadiusCol],'symmetric');           
    
            % Flattened outputs for parfor
            nu_lin  = zeros(nlines*nwidths,1,'single');
            de1_lin = zeros(nlines*nwidths,1,'single');
            de2_lin = zeros(nlines*nwidths,1,'single');
    
            parfor idx_pix = 1:(nlines*nwidths)
                [kk,jj] = ind2sub([nlines, nwidths], idx_pix);
    
                x_global  = jj+RadiusCol;
                y_global  = kk+RadiusRow;
    
                MasterValue = m1(y_global-RadiusRow:y_global+RadiusRow, ...
                                x_global-RadiusCol:x_global+RadiusCol);
                SlaveValue  = m2(y_global-RadiusRow:y_global+RadiusRow, ...
                                x_global-RadiusCol:x_global+RadiusCol);
                InterfValue = Intf(y_global-RadiusRow:y_global+RadiusRow, ...
                                x_global-RadiusCol:x_global+RadiusCol);
    
                MasterValue = MasterValue(SHP.PixelInd(:,idx_pix));
                SlaveValue  = SlaveValue(SHP.PixelInd(:,idx_pix));
                InterfValue = InterfValue(SHP.PixelInd(:,idx_pix));
    
                nu_lin(idx_pix)  = sum(InterfValue);
                de1_lin(idx_pix) = sum(MasterValue);
                de2_lin(idx_pix) = sum(SlaveValue);
            end
    
            % Reshape back to 2D after parfor
            nu  = reshape(nu_lin, [nlines,nwidths]);
            de1 = reshape(de1_lin,[nlines,nwidths]);
            de2 = reshape(de2_lin,[nlines,nwidths]);
    
            Coh(ii,ss,:,:) = nu./sqrt(de1.*de2);         
        end    
        fprintf('Coherence progress: %d / %d is finished...\n',ii,npages);
    end
    
    % Make mirror operator
    temp = ones(1,npages+1) ;
    for jj = 1:nwidths
        for kk= 1:nlines       
            W = Coh(:, :,kk,jj) ;                
            Coh(:, :,kk,jj) = W + (W - diag(temp))';       
        end
    end
    
    t=toc;
    disp(['Coherence matrix estimation operation completed in ',num2str(t/60),' minute(s).']);
    disp('Done!');
    save(fullfile(InSAR_path, 'tomo', 'coh.mat'),'Coh','reference_ind','-v7.3');    
    end
    