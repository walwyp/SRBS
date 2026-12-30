warning('off', 'all');
addpath(fullfile(getenv('LOFS_DIR'), 'LOFS_Octave', 'source_codes')); addpath('patch'); addpath('mi');
arg = argv(); name = arg{1}; runs = str2num(arg{2}); methods = strsplit(arg{3}, ',');
fid = fopen(sprintf('lofs_out_d_%s.txt', name), 'a');
for run = runs
  S = load(sprintf('lofs_runs_d/%s_%d.mat', name, run)); data = S.data; [n, p] = size(data);
  for mi_ = 1:numel(methods)
    m = methods{mi_}; t0 = tic;
    if strcmp(m, 'Fast-OSFS-d')
      sel = fast_osfs_d(data, p, 0.01, 'g2');
    elseif strcmp(m, 'SAOLA-mi')
      sel = saola_mi(data, 0);
    else
      ng = ceil((p - 1) / 100); g = cell(1, ng);
      for k = 1:ng, g{k} = (100*(k-1)+1):min(100*k, p-1); end
      sel = saloa_group_mi(g, data, p, 0);
    end
    fprintf(fid, '%s\t%d\t%s\t%.3f\t%s\n', name, run, m, toc(t0), num2str(sel(:)'));
    fflush(fid);
  end
end
fclose(fid);
