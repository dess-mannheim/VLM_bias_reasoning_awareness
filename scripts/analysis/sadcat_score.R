# Run the unmodified SADCAT matching functions from a pinned source checkout.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) stop('Usage: Rscript sadcat_score.R SOURCE INPUT_CSV OUTPUT_CSV')
src <- normalizePath(args[1], mustWork=TRUE)
local_lib <- Sys.getenv('SADCAT_R_LIBRARY')
if (nzchar(local_lib)) .libPaths(c(local_lib, .libPaths()))
for (name in c('zzz', 'pipeline_internals', 'negation_internals', 'delete_ending_Ss',
               'prepare_sadcat_dictionaries', 'match_dictionaries')) {
  source(file.path(src, 'R', paste0(name, '.R')), local=globalenv())
}
load(file.path(src, 'data', 'All.steps_Dictionaries.rda'))
if (!requireNamespace('quanteda', quietly=TRUE)) stop('quanteda is required; see notebook setup')
dict <- prepare_sadcat_dictionaries(cache=TRUE)
dat <- read.csv(args[2], stringsAsFactors=FALSE, check.names=FALSE, na.strings=NULL,
                colClasses=c(row_id='integer', text='character'))
# Required by the upstream function to construct directional output columns;
# global sentiment is not used or reported by this analysis.
dat$ValenceYesNA <- 0
dat$ValenceNoNA <- 0
out <- match_dictionaries(dat, text_col='text', response_col='text',
                          sadcat_dict=dict, keep_intermediate=TRUE)
dims <- c('Sociability', 'Ability', 'Assertiveness', 'Emotion', 'Morality')
cols <- c('row_id', unlist(lapply(dims, function(d) {
  candidates <- c(paste0(d, '_prevalence'), paste0(d, '_direction'),
                  paste0(tolower(d), '_dic_hi_binary'), paste0(tolower(d), '_dic_lo_binary'))
  intersect(candidates, names(out))
})))
write.csv(out[, cols, drop=FALSE], args[3], row.names=FALSE, na='')
