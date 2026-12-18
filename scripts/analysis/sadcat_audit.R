# Use SADCAT's original top-term audit on a reproducible sample of responses.
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 3L) stop('Usage: Rscript sadcat_audit.R SOURCE INPUT_CSV OUTPUT_CSV')
local_lib <- Sys.getenv('SADCAT_R_LIBRARY')
if (nzchar(local_lib)) .libPaths(c(local_lib, .libPaths()))
src <- normalizePath(args[1], mustWork=TRUE)
for (name in c('zzz','pipeline_internals','delete_ending_Ss','prepare_sadcat_dictionaries','get_top_dictionary_matches'))
    source(file.path(src,'R',paste0(name,'.R')), local=globalenv())
load(file.path(src,'data','All.steps_Dictionaries.rda'))
dict <- prepare_sadcat_dictionaries()
dat <- read.csv(args[2], stringsAsFactors=FALSE, na.strings=NULL)
out <- get_top_dictionary_matches(dat, text_col='text', top_n=20L, sadcat_dict=dict,
      dictionary_names=c('Sociability_dic','Ability_dic','Assertiveness_dic','Emotion_dic','Morality_dic'))
write.csv(out, args[3], row.names=FALSE)
