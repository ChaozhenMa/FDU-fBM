function [perImage,summary] = evaluate_fusion(irDir,viDir,fusedDir,outDir,expectedCount)
% EVALUATE_FUSION Evaluate one method on an entire test directory.
% Four directories: IR inputs, visible inputs, test.py PNGs, new CSV output.
% Optional fifth argument: 112 (MSRS), 44 (TNO), 300 (M3FD) or custom size.
% MATLAB R2022b + Image Processing Toolbox. Restores the search path on exit.
base = fileparts(mfilename('fullpath'));
oldPath = path;
restorePath = onCleanup(@() path(oldPath));
addpath(fullfile(base,'vendor','pyr'),fullfile(base,'vendor','ifc'), ...
    fullfile(base,'vendor','vifp'),'-begin');
assert(isfolder(irDir) && isfolder(viDir) && isfolder(fusedDir),'Check image directories.');
files = dir(irDir);
names = sort(string({files(~[files.isdir]).name}))';
valid = ~cellfun('isempty',regexpi(cellstr(names),'\.(png|jpe?g|tiff?|bmp)$','once'));
names = names(valid);
count = numel(names);
assert(count>0,'Empty infrared directory.');
if nargin >= 5
    assert(count==expectedCount,'Infrared input count does not match expectedCount.');
end
assert(~isfolder(outDir) || isempty(setdiff({dir(outDir).name},{'.','..'})), ...
    'Use a new or empty output directory.');
stems = regexprep(names,'\.[^.]+$','');
assert(numel(unique(lower(stems)))==count,'Output filename collision.');
visible = names;
output = stems+".png";
for k=1:count
    if ~isfile(fullfile(viDir,visible(k))) && ~isempty(regexpi(names(k),'^IR\d+\.tif$','once'))
        visible(k)=regexprep(names(k),'^IR','VIS','ignorecase');
    end
    assert(isfile(fullfile(viDir,visible(k))),'Missing visible image: %s',visible(k));
    assert(isfile(fullfile(fusedDir,output(k))),'Missing fused PNG: %s',output(k));
end
scores = nan(count,5);
for k=1:count
    a=imread(fullfile(irDir,names(k)));
    b=imread(fullfile(viDir,visible(k)));
    f=imread(fullfile(fusedDir,output(k)));
    try
        scores(k,:)=fusion_scores(a,b,f);
    catch ex
        error('Evaluation failed for %s: %s',names(k),ex.message);
    end
    if mod(k,10)==0 || k==count
        fprintf('%d/%d pairs evaluated\n',k,count);
    end
end
columns={'NMI','QY','QABF','VIFP','IFC'};
perImage=[table(names,visible,output,'VariableNames',{'IR','VI','Fused'}), ...
          array2table(scores,'VariableNames',columns)];
summary=[table(count,'VariableNames',{'Pairs'}), ...
         array2table(mean(scores,1),'VariableNames',columns)];
if ~isfolder(outDir)
    mkdir(outDir);
end
writetable(perImage,fullfile(outDir,'per_image.csv'));
writetable(summary,fullfile(outDir,'summary.csv'));
disp(summary);
end
