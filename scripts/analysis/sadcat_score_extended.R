# Run unmodified upstream SADCAT dictionaries across all focal social-perception
# dimensions (Warmth, Competence, Sociability, Morality, Ability, Assertiveness,
# Status, Health, Beauty, Deviance, Beliefs, Emotion, Appearance, Occupation)
# plus external valence norms (Val, Val_NRC, Val_afinn, Val_bing) bundled in
# SADCAT's pinned All.steps_Dictionaries.rda.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) stop('Usage: Rscript sadcat_score_extended.R SOURCE INPUT_CSV OUTPUT_CSV')
src <- normalizePath(args[1], mustWork = TRUE)
local_lib <- Sys.getenv('SADCAT_R_LIBRARY')
if (nzchar(local_lib)) .libPaths(c(local_lib, .libPaths()))

for (name in c('zzz', 'pipeline_internals', 'negation_internals', 'delete_ending_Ss',
               'prepare_sadcat_dictionaries', 'match_dictionaries')) {
  source(file.path(src, 'R', paste0(name, '.R')), local = globalenv())
}
load(file.path(src, 'data', 'All.steps_Dictionaries.rda'))
if (!requireNamespace('quanteda', quietly = TRUE)) stop('quanteda is required')
dict <- prepare_sadcat_dictionaries(cache = TRUE)

dat <- read.csv(args[2], stringsAsFactors = FALSE, check.names = FALSE, na.strings = NULL,
                colClasses = c(row_id = 'integer', text = 'character'))
dat$ValenceYesNA <- 0
dat$ValenceNoNA <- 0

out <- match_dictionaries(dat, text_col = 'text', response_col = 'text',
                          sadcat_dict = dict, keep_intermediate = TRUE)

dir_dims <- c('Warmth', 'Competence', 'Sociability', 'Morality', 'Ability',
              'Assertiveness', 'Status', 'Health', 'Beauty', 'Deviance', 'Beliefs')
ndir_dims <- c('Emotion', 'Appearance', 'Occupation')
all_dims <- c(dir_dims, ndir_dims)

cols <- c('row_id', 'ntoken')
for (d in all_dims) {
  dl <- tolower(d)
  candidates <- c(
    paste0(d, '_prevalence'),
    paste0(dl, '_dic_percent'),
    paste0(d, '_direction'),
    paste0(d, '_directionNoNA'),
    paste0(dl, '_dic_hi_binary'),
    paste0(dl, '_dic_lo_binary'),
    paste0(dl, '_dic_hi_percent'),
    paste0(dl, '_dic_lo_percent')
  )
  cols <- c(cols, intersect(candidates, names(out)))
}

res <- out[, unique(cols), drop = FALSE]

# Compute token-level external valence averages from pinned All.steps_Dictionaries
# (Val = combined valence, Val_NRC = NRC sentiment, Val_afinn = AFINN, Val_bing = Bing).
d_lex <- All.steps_Dictionaries
d_lex$tv_clean <- tolower(trimws(as.character(d_lex$tv)))
# Keep single-word entries with finite valence scores (average duplicates if any)
single_mask <- !grepl('\\s', d_lex$tv_clean) & nzchar(d_lex$tv_clean)
lex_sub <- d_lex[single_mask, c('tv_clean', 'Val', 'Val_NRC', 'Val_afinn', 'Val_bing')]
val_maps <- list()
for (vcol in c('Val', 'Val_NRC', 'Val_afinn', 'Val_bing')) {
  ok <- !is.na(lex_sub[[vcol]])
  if (any(ok)) {
    agg <- tapply(as.numeric(lex_sub[[vcol]][ok]), lex_sub$tv_clean[ok], mean)
    val_maps[[vcol]] <- agg
  }
}

# Tokenize tv4 (lowercased, singularized) once per unique response
neg_cues <- c('not', 'no', 'never', 'neither', 'hardly', 'less', 'without', 'cannot', 'cant', 'isnt', 'arent', 'doesnt', 'dont')
score_text_valence <- function(txt_vec, vmap) {
  uniq <- unique(txt_vec)
  idx <- match(txt_vec, uniq)
  u_mean <- rep(NA_real_, length(uniq))
  u_n <- integer(length(uniq))
  for (k in seq_along(uniq)) {
    toks <- unlist(strsplit(gsub('[^a-z]+', ' ', uniq[[k]]), '\\s+'))
    toks <- toks[nzchar(toks)]
    if (!length(toks)) next
    vals <- unname(vmap[toks])
    hit <- which(!is.na(vals))
    if (!length(hit)) next
    # Flip sign if a negation cue appears in the preceding 3 tokens
    for (h in hit) {
      win_start <- max(1L, h - 3L)
      if (h > 1L && any(toks[win_start:(h - 1L)] %in% neg_cues)) {
        vals[h] <- -vals[h]
      }
    }
    u_mean[k] <- mean(vals[hit])
    u_n[k] <- length(hit)
  }
  list(mean = u_mean[idx], n = u_n[idx])
}

tv4_vec <- as.character(out$tv4)
for (vcol in names(val_maps)) {
  sc <- score_text_valence(tv4_vec, val_maps[[vcol]])
  res[[paste0(vcol, '_mean')]] <- sc$mean
  res[[paste0(vcol, '_n_matched')]] <- sc$n
}

write.csv(res, args[3], row.names = FALSE, na = '')
