library(shiny)
library(syuzhet)
library(e1071)
library(caret)
library(tidyverse)
library(caTools)

# ── Train models when app starts ──────────────────────────────────
if (!file.exists("fake_reviews.csv")) {
  download.file(
    "https://raw.githubusercontent.com/SayamAlt/Fake-Reviews-Detection/main/fake%20reviews%20dataset.csv",
    destfile = "fake_reviews.csv"
  )
}

df <- read.csv("fake_reviews.csv", stringsAsFactors = FALSE)
df <- df %>% drop_na() %>% distinct()
df$label <- ifelse(df$label == "OR", "Genuine", "Fake")
df$label <- as.factor(df$label)

clean_text <- function(text) {
  text <- tolower(text)
  text <- gsub("[^a-z ]", " ", text)
  text <- gsub("\\s+", " ", text)
  trimws(text)
}

df$clean_review    <- sapply(df$text_, clean_text)
df$review_length   <- nchar(df$clean_review)
df$word_count      <- sapply(strsplit(df$clean_review, " "), length)
df$sentiment_score <- get_sentiment(df$clean_review, method = "afinn")
df$rating          <- as.numeric(df$rating)
df$extreme_rating  <- ifelse(df$rating %in% c(1, 5), 1, 0)

features <- df %>%
  select(review_length, word_count, sentiment_score,
         rating, extreme_rating, label)

set.seed(42)
split    <- sample.split(features$label, SplitRatio = 0.70)
train_df <- subset(features, split == TRUE)

nb_model <- naiveBayes(label ~ ., data = train_df)
lr_model <- glm(label ~ ., data = train_df, family = binomial)
cat("Models trained!\n")

# ── Helper functions ──────────────────────────────────────────────
extract_features <- function(text, rating) {
  clean <- clean_text(text)
  data.frame(
    review_length   = nchar(clean),
    word_count      = length(strsplit(clean, " ")[[1]]),
    sentiment_score = get_sentiment(clean, method = "afinn"),
    rating          = as.numeric(rating),
    extreme_rating  = ifelse(as.numeric(rating) %in% c(1, 5), 1, 0)
  )
}

get_flags <- function(text, rating, sentiment) {
  flags     <- c()
  lower     <- tolower(text)
  words     <- length(strsplit(trimws(text), "\\s+")[[1]])
  exclam    <- nchar(text) - nchar(gsub("!", "", text))
  caps      <- nchar(text) - nchar(gsub("[A-Z]", "", text))
  cap_ratio <- caps / nchar(text)

  exaggerated <- c("absolutely","best ever","life changing","must buy","100%","totally perfect")
  generic     <- c("highly recommend","best purchase","must buy","great product")

  if (words < 15) flags <- c(flags, "Very short review (under 15 words)")
  else            flags <- c(flags, paste("Normal review length (", words, "words)"))
  if (exclam > 3) flags <- c(flags, paste("Too many exclamation marks (", exclam, "found)"))
  if (cap_ratio > 0.15) flags <- c(flags, "Unusual amount of capital letters")
  if (as.numeric(rating) == 5 && sentiment < 1)
    flags <- c(flags, "5-star rating but low positive sentiment")
  if (sum(sapply(exaggerated, function(e) grepl(e, lower))) > 0)
    flags <- c(flags, "Exaggerated phrases detected")
  if (sum(sapply(generic, function(g) grepl(g, lower))) >= 2)
    flags <- c(flags, "Multiple generic phrases detected")
  if (as.numeric(rating) %in% c(1, 5))
    flags <- c(flags, "Extreme rating — higher fake risk")
  flags
}

# ── UI ────────────────────────────────────────────────────────────
ui <- fluidPage(
  tags$head(tags$style(HTML("
    body { background:#f4f6f9; font-family:Arial,sans-serif; }
    .wrap {
      background:white; border-radius:12px; padding:32px;
      max-width:640px; margin:40px auto;
      box-shadow:0 2px 12px rgba(0,0,0,0.08);
    }
    h2 { font-size:22px; font-weight:700; margin-bottom:6px; }
    .sub { font-size:14px; color:#666; margin-bottom:24px; }
    .result-box { border-radius:10px; padding:20px; margin-top:20px; border:1.5px solid; }
    .genuine-box { background:#f0faf0; border-color:#3b7a3b; }
    .fake-box    { background:#fff5f5; border-color:#c0392b; }
    .verdict { font-size:26px; font-weight:700; margin-bottom:6px; }
    .vgenuine { color:#1a5c1a; }
    .vfake    { color:#b91c1c; }
    .conf     { font-size:14px; color:#555; margin-bottom:14px; }
    .mrow     { display:flex; gap:12px; margin-bottom:14px; }
    .mbox     {
      flex:1; background:#fff; border:1px solid #eee;
      border-radius:8px; padding:10px; text-align:center;
    }
    .mval { font-size:20px; font-weight:700; }
    .mlbl { font-size:11px; color:#888; margin-top:2px; }
    .flag { font-size:13px; color:#555; padding:5px 0; border-bottom:1px solid #eee; }
    .flag:last-child { border-bottom:none; }
    .nbadge { background:#dbeafe; color:#1e3a8a; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:600; margin-right:6px; display:inline-block; margin-bottom:10px; }
    .lbadge { background:#ede9fe; color:#3b0764; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:600; display:inline-block; margin-bottom:10px; }
    #analyze_btn {
      background:#2563eb; color:white; border:none;
      padding:13px 0; width:100%; font-size:15px;
      font-weight:600; border-radius:8px; cursor:pointer; margin-top:8px;
    }
    #analyze_btn:hover { background:#1d4ed8; }
  "))),

  div(class = "wrap",
    h2("Fake Review Detector"),
    p(class = "sub", "Powered by your Naive Bayes & Logistic Regression R models"),

    textAreaInput("review_text",
      label       = "Paste product review here:",
      placeholder = "e.g. This product is absolutely amazing!! Best purchase ever!!",
      rows        = 5,
      width       = "100%"
    ),

    fluidRow(
      column(6,
        selectInput("rating", "Star rating:",
          choices  = c("1 star"=1,"2 stars"=2,"3 stars"=3,"4 stars"=4,"5 stars"=5),
          selected = 5
        )
      ),
      column(6,
        selectInput("category", "Product category:",
          choices = c("Electronics","Clothing","Home & Kitchen",
                      "Beauty","Books","Toys","Sports","Other")
        )
      )
    ),

    actionButton("analyze_btn", "Analyze Review"),
    uiOutput("result_output")
  )
)

# ── Server ────────────────────────────────────────────────────────
server <- function(input, output, session) {
  observeEvent(input$analyze_btn, {
    req(input$review_text)
    
    text   <- input$review_text
    rating <- input$rating
    feat   <- extract_features(text, rating)
    
    nb_pred     <- predict(nb_model, feat)
    nb_prob     <- predict(nb_model, feat, type = "raw")
    nb_conf     <- round(max(nb_prob) * 100, 1)
    nb_label    <- as.character(nb_pred)
    
    lr_prob_val <- predict(lr_model, feat, type = "response")
    lr_label    <- ifelse(lr_prob_val > 0.5, "Genuine", "Fake")
    lr_conf     <- round(ifelse(lr_prob_val > 0.5,
                                lr_prob_val * 100,
                                (1 - lr_prob_val) * 100), 1)
    
    verdict    <- nb_label
    is_genuine <- verdict == "Genuine"
    sentiment  <- get_sentiment(clean_text(text), method = "afinn")
    flags      <- get_flags(text, rating, sentiment)
    words      <- length(strsplit(trimws(text), "\\s+")[[1]])
    exclam     <- nchar(text) - nchar(gsub("!", "", text))
    icon       <- if (is_genuine) "\u2713" else "\u2715"
    
    # ✅ FIX: build all values BEFORE passing into renderUI
    card_class    <- if (is_genuine) "genuine-box" else "fake-box"
    verdict_class <- if (is_genuine) "vgenuine"    else "vfake"
    sent_display  <- if (sentiment >= 0) paste0("+", sentiment) else as.character(sentiment)
    
    flag_html <- paste(
      sapply(flags, function(f) paste0('<div class="flag">', f, '</div>')),
      collapse = ""
    )
    
    html_out <- paste0('
      <div class="result-box ', card_class, '">
        <div class="verdict ', verdict_class, '">', icon, ' ', verdict, ' Review</div>
        <div>
          <span class="nbadge">Naive Bayes: ', nb_label, ' (', nb_conf, '%)</span>
          <span class="lbadge">Logistic Reg: ', lr_label, ' (', lr_conf, '%)</span>
        </div>
        <div class="mrow">
          <div class="mbox">
            <div class="mval">', words, '</div>
            <div class="mlbl">Word count</div>
          </div>
          <div class="mbox">
            <div class="mval">', sent_display, '</div>
            <div class="mlbl">Sentiment</div>
          </div>
          <div class="mbox">
            <div class="mval">', exclam, '</div>
            <div class="mlbl">Exclamations</div>
          </div>
        </div>
        <div>', flag_html, '</div>
      </div>
    ')
    
    # ✅ FIX: renderUI just displays the already-built html_out
    output$result_output <- renderUI({
      HTML(html_out)
    })
  })
}
# ── Launch ────────────────────────────────────────────────────────
shinyApp(ui = ui, server = server)