% Anytime outputs of the official LOFS saola_mi: run it on the first k features only.
% saola_mi processes features one at a time without look-ahead, so this equals its state after k features.
warning('off', 'all');
addpath(fullfile(getenv('LOFS_DIR'), 'LOFS_Octave', 'source_codes')); addpath('patch'); addpath('mi');
arg = argv(); name = arg{1}; runs = str2num(arg{2}); ks = str2num(arg{3});
fid = fopen(sprintf('lofs_any_d_%s.txt', name), 'a');
for run = runs
  S = load(sprintf('lofs_runs_d/%s_%d.mat', name, run)); data = S.data; [n, p] = size(data);
  for k = ks
    sel = saola_mi([data(:, 1:k), data(:, p)], 0);
    fprintf(fid, '%s\t%d\t%d\t%s\n', name, run, k, num2str(sel(:)'));
    fflush(fid);
  end
end
fclose(fid);
