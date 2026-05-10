"%||%" <- function(x, y) if (is.null(x) || is.na(x)) y else x

message("STAT 2610SEF | Text Mining & Classification Pipeline (R)")

# --- 1. Load Required Libraries -------------------------------------------------
required_pkgs <- c(
  "tm", "SnowballC", "wordcloud", "ggplot2", "ggrepel", "cluster",
  "topicmodels", "tidytext", "dplyr", "reshape2", "fpc", "jsonlite", "RColorBrewer"
)

install_if_missing <- function(pkgs) {
  repos <- c(CRAN = "https://cloud.r-project.org")
  missing <- pkgs[!sapply(pkgs, requireNamespace, quietly = TRUE)]
  if (length(missing)) {
    install.packages(missing, repos = repos)
  }
}

install_if_missing(required_pkgs)

suppressPackageStartupMessages({
  library(tm)
  library(SnowballC)
  library(wordcloud)
  library(ggplot2)
  library(ggrepel)
  library(cluster)
  library(topicmodels)
  library(tidytext)
  library(dplyr)
  library(reshape2)
  library(fpc)
  library(jsonlite)
})

# --- 2. Resolve Paths (no setwd side-effects) ----------------------------------
safe_dirname <- function() {
  tryCatch(dirname(normalizePath(sys.frame(1)$ofile)), error = function(e) normalizePath(getwd()))
}

root_dir <- safe_dirname()
data_dir <- file.path(root_dir, "Dataset")
if (!dir.exists(data_dir)) stop("Dataset folder not found: ", data_dir)

choose_output_dir <- function(root_dir) {
  candidates <- c(file.path(root_dir, "artifacts"), file.path(tempdir(), "STAT2610_artifacts"))
  for (d in candidates) {
    ok <- tryCatch({
      dir.create(d, recursive = TRUE, showWarnings = FALSE)
      tf <- tempfile(tmpdir = d)
      writeLines("ok", tf)
      unlink(tf)
      TRUE
    }, error = function(e) FALSE)
    if (ok) return(d)
  }
  stop("No writable output directory found. Free up local disk space and try again.")
}

output_dir <- choose_output_dir(root_dir)
message("Outputs will be written to: ", output_dir)

dataset_files <- list.files(data_dir, pattern = "\\.txt$", full.names = TRUE)
if (length(dataset_files) < 10) stop("Expected at least 10 text files in Dataset/")

basename_no_ext <- function(path) tools::file_path_sans_ext(basename(path))

save_png_plot <- function(filename, width, height, expr) {
  out_path <- file.path(output_dir, filename)
  grDevices::png(out_path, width = width, height = height)
  tryCatch({
    res <- force(expr)
    if (inherits(res, "ggplot")) {
      print(res)
    }
  }, finally = {
    grDevices::dev.off()
  })
  if (!file.exists(out_path)) stop("Failed to create plot: ", out_path)
  out_path
}

# --- 3. Dataset Analysis (Rubric: dataset visualization) -----------------------
count_words <- function(path) {
  txt <- readLines(path, warn = FALSE, encoding = "UTF-8")
  txt <- iconv(txt, "UTF-8", "UTF-8", sub="")
  tokens <- unlist(strsplit(paste(txt, collapse = " "), "\\s+"))
  tokens <- tokens[nzchar(tokens)]
  length(tokens)
}

word_counts <- vapply(dataset_files, count_words, numeric(1))
df_dataset <- data.frame(Document = basename_no_ext(dataset_files), WordCount = word_counts)

dataset_viz_path <- save_png_plot("dataset_viz.png", 900, 550, {
  ggplot(df_dataset, aes(x = Document, y = WordCount, fill = Document)) +
  geom_col(show.legend = FALSE) +
  geom_hline(yintercept = 2000, linetype = "dashed", color = "red", linewidth = 1) +
  annotate("text", x = 1.5, y = 2100, label = "2000 word minimum", color = "red") +
  labs(title = "Dataset Analysis: Word Count per Document", x = "Document", y = "Total Words") +
  theme_minimal(base_size = 13) +
  coord_cartesian(ylim = c(min(df_dataset$WordCount) * 0.9, max(df_dataset$WordCount) * 1.05))
})

# --- 4. Preprocessing -----------------------------------------------------------
toSpace <- content_transformer(function(x, pattern) gsub(pattern, " ", x))

corpus <- VCorpus(DirSource(data_dir, encoding = "UTF-8"))
corpus <- tm_map(corpus, content_transformer(function(x) iconv(x, "UTF-8", "UTF-8", sub="")))
corpus <- tm_map(corpus, content_transformer(tolower))
corpus <- tm_map(corpus, toSpace, "[-/|@]")
corpus <- tm_map(corpus, removePunctuation)
corpus <- tm_map(corpus, removeNumbers)
corpus <- tm_map(corpus, removeWords, stopwords("english"))
corpus <- tm_map(corpus, stripWhitespace)
corpus <- tm_map(corpus, stemDocument)

# --- 5. DTM + TF-IDF -----------------------------------------------------------
dtm <- DocumentTermMatrix(corpus)
dtm_tfidf <- weightTfIdf(dtm)
tfidf_matrix <- as.matrix(dtm_tfidf)
vocab_size <- length(Terms(dtm_tfidf))

word_freq <- sort(colSums(tfidf_matrix), decreasing = TRUE)
df_freq <- data.frame(word = names(word_freq), freq = word_freq)

wordcloud_path <- save_png_plot("wordcloud.png", 900, 900, {
  wordcloud(words = df_freq$word, freq = df_freq$freq, min.freq = 5, max.words = 150,
          random.order = FALSE, rot.per = 0.3, colors = brewer.pal(8, "Dark2"))
})

top20 <- head(df_freq, 20)
freq_bar_path <- save_png_plot("freq_bar.png", 900, 550, {
  ggplot(top20, aes(x = reorder(word, freq), y = freq, fill = freq)) +
  geom_col(show.legend = FALSE) +
  coord_flip() +
  labs(title = "Top 20 TF-IDF Weighted Terms", x = "Term", y = "Weighted Frequency") +
  theme_minimal(base_size = 13)
})

# --- 6. K-Means Clustering + Evaluation (Silhouette) ---------------------------
set.seed(42)
dtm_dense <- removeSparseTerms(dtm, 0.89)
dense_matrix <- as.matrix(dtm_dense)
k <- 3
kmeans_res <- kmeans(dense_matrix, centers = k, nstart = 25)

sil <- silhouette(kmeans_res$cluster, dist(dense_matrix))
silhouette_mean <- mean(sil[, 3])

evaluation_viz_path <- save_png_plot("evaluation_viz.png", 900, 600, {
  plot(sil, col = 1:k, border = NA, main = "Evaluation Results: Silhouette Plot for K-Means")
})

pca <- prcomp(dense_matrix, center = TRUE, scale. = FALSE)
df_pca <- data.frame(pca$x[, 1:2], cluster = factor(kmeans_res$cluster), document = rownames(pca$x))

kmeans_pca_path <- save_png_plot("kmeans_pca.png", 900, 600, {
  ggplot(df_pca, aes(x = PC1, y = PC2, color = cluster, label = document)) +
  geom_point(size = 5) +
  geom_text_repel() +
  labs(title = "Classification Visualization: K-Means PCA Projection", x = "PC1", y = "PC2") +
  theme_minimal(base_size = 13)
})

# --- 7. Topic Modeling (LDA) ---------------------------------------------------
rowTotals <- apply(dtm, 1, sum)
dtm_non_empty <- dtm[rowTotals > 0, ]
lda_k <- 3
lda_model <- LDA(dtm_non_empty, k = lda_k, control = list(seed = 1234))

ap_topics <- tidy(lda_model, matrix = "beta")
top_terms <- ap_topics %>%
  group_by(topic) %>%
  slice_max(beta, n = 10) %>%
  ungroup() %>%
  arrange(topic, -beta)

lda_topics_path <- save_png_plot("lda_topics.png", 1100, 650, {
  top_terms %>%
  mutate(term = reorder_within(term, beta, topic)) %>%
  ggplot(aes(beta, term, fill = factor(topic))) +
  geom_col(show.legend = FALSE) +
  facet_wrap(~topic, scales = "free") +
  scale_y_reordered() +
  labs(title = "LDA Topic Modeling: Top Terms", x = "Beta (Probability)", y = NULL) +
  theme_minimal(base_size = 13)
})

# --- 8. Exports ---------------------------------------------------------------
kmeans_assignments <- data.frame(Document = rownames(dense_matrix), Cluster = kmeans_res$cluster)
lda_terms_out <- top_terms %>% select(topic, term, beta)

metrics <- list(
  dataset = df_dataset,
  vocabulary_size = vocab_size,
  kmeans_k = k,
  silhouette_mean = silhouette_mean,
  lda_k = lda_k
)

dataset_wordcounts_path <- file.path(output_dir, "dataset_wordcounts.csv")
kmeans_assignments_path <- file.path(output_dir, "kmeans_assignments.csv")
lda_top_terms_path <- file.path(output_dir, "lda_top_terms.csv")
metrics_summary_path <- file.path(output_dir, "metrics_summary.json")

write.csv(df_dataset, dataset_wordcounts_path, row.names = FALSE)
write.csv(kmeans_assignments, kmeans_assignments_path, row.names = FALSE)
write.csv(lda_terms_out, lda_top_terms_path, row.names = FALSE)
write_json(metrics, metrics_summary_path, pretty = TRUE, auto_unbox = TRUE)

generated_files <- c(
  dataset_viz_path,
  wordcloud_path,
  freq_bar_path,
  evaluation_viz_path,
  kmeans_pca_path,
  lda_topics_path,
  dataset_wordcounts_path,
  kmeans_assignments_path,
  lda_top_terms_path,
  metrics_summary_path
)

manifest_path <- file.path(output_dir, "output_manifest.txt")
writeLines(generated_files, manifest_path)

message(sprintf("Complete. Silhouette mean = %.3f | Vocabulary size = %s | Files: %s", silhouette_mean, vocab_size, length(dataset_files)))
message("Generated files:")
invisible(lapply(generated_files, function(p) message(" - ", p)))
message("Manifest: ", manifest_path)
