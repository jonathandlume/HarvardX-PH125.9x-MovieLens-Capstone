############################################################
#   MovieLens: Dataset Recommendation System
#   
#   Name: Jonathan D. Lumé
#   HarvardX
#   PH125.8x: Data Science: Capstone
#   Professor Rafael Irizarry
#   
#   Date: December 6, 2026
#   R script to build and evaluate a movie-rating prediction algorithm
#   using the expanded MovieLens 10M dataset for capstone project.
#   
#   | Section |                   Content
#   | 1       | Create edx and final holdout test sets
#   | 2       | Verify dataset dimensions and structure
#   | 3       | Create date and year variables
#   | 4       | Exploratory data analysis
#   | 5       | Create development training and validation sets
#   | 6       | Define the RMSE function
#   | 7       | Global-average baseline
#   | 8       | Regularized movie effects
#   | 9       | Regularized movie and user effects
#   | 10      | Regularized movie, user, and year effects
#   | 11      | Compare candidate models and validation RMSE
#   | 12      | Refit selected model using all edx data
#   | 13      | Evaluate final holdout RMSE
#   | 14      | Export project outputs
#   
############################################################

##########################################################
#   Begin
##########################################################

# Define the project output directory.
# getwd() retrieves the current R working directory. ---------------------------------
output_dir <- getwd()

##########################################################
# 1. CREATE edx AND Final_holdout_test SETS
# This is the code snippet, the project instruction states,
# my final code must be based off of.
##########################################################

# Note: this process could take a couple of minutes

# Per project grading rubric, packages are automatically installed
# with if(!require) statements. ---------------------------------
if(!require(tidyverse)) install.packages("tidyverse", repos = "http://cran.us.r-project.org")
if(!require(caret)) install.packages("caret", repos = "http://cran.us.r-project.org")
if(!require(lubridate)) install.packages("lubridate", repos = "http://cran.us.r-project.org")

library(tidyverse)
library(caret)
library(lubridate)

# MovieLens 10M dataset: ---------------------------------
# https://grouplens.org/datasets/movielens/10m/
# http://files.grouplens.org/datasets/movielens/ml-10m.zip

options(timeout = 120)

dl <- "ml-10M100K.zip"
if(!file.exists(dl))
  download.file("https://files.grouplens.org/datasets/movielens/ml-10m.zip", dl)

ratings_file <- "ml-10M100K/ratings.dat"
if(!file.exists(ratings_file))
  unzip(dl, ratings_file)

movies_file <- "ml-10M100K/movies.dat"
if(!file.exists(movies_file))
  unzip(dl, movies_file)

ratings <- as.data.frame(str_split(read_lines(ratings_file), fixed("::"), simplify = TRUE),
                         stringsAsFactors = FALSE)
colnames(ratings) <- c("userId", "movieId", "rating", "timestamp")
ratings <- ratings %>%
  mutate(userId = as.integer(userId),
         movieId = as.integer(movieId),
         rating = as.numeric(rating),
         timestamp = as.integer(timestamp))

movies <- as.data.frame(str_split(read_lines(movies_file), fixed("::"), simplify = TRUE),
                        stringsAsFactors = FALSE)
colnames(movies) <- c("movieId", "title", "genres")
movies <- movies %>%
  mutate(movieId = as.integer(movieId))

movielens <- left_join(ratings, movies, by = "movieId")

# Final hold-out test set will be 10% of MovieLens data ---------------------------------
set.seed(1, sample.kind="Rounding") # if using R 3.6 or later

# set.seed(1) # if using R 3.5 or earlier ---------------------------------
test_index <- createDataPartition(y = movielens$rating, times = 1, p = 0.1, list = FALSE)
edx <- movielens[-test_index,]
temp <- movielens[test_index,]

# Make sure userId and movieId in final hold-out test set are also in edx set ---------------------------------
final_holdout_test <- temp %>% 
  semi_join(edx, by = "movieId") %>%
  semi_join(edx, by = "userId")

# Add rows removed from final hold-out test set back into edx set ---------------------------------
removed <- anti_join(temp, final_holdout_test)
edx <- rbind(edx, removed)

############################################################
# 2. edx VERIFICATION
# I am demonstrating previewing the final result and verifying the number of rows
# and columns are correct here, as the data is quite large.
# 9,000,055 rows and 6 columns are confirmed.
############################################################

# Make sure the edx data frame exists ---------------------------------
if (!exists("edx")) stop("The object `edx` was not created in your session. Run the code above first.")

# Print edx header for verification ---------------------------------
head(edx)

# Get the number of rows and columns ---------------------------------
n_rows    <- nrow( edx )
n_cols    <- ncol( edx )

cat("\nNumber of rows:   ", format(n_rows, big.mark = ","),     "\n",
    "Number of columns:", format(n_cols, big.mark = "-"), "\n")

# Check that the ratings file produced exactly four columns.
# ncol() returns the number of columns in a data frame. ---------------------------------
if (ncol(ratings) != 4) {
  stop("ratings.dat did not produce exactly four columns.")
}

# Confirm that the movie file produced three columns. ---------------------------------
if (ncol(movies) != 3) {
  stop("movies.dat did not produce exactly three columns.")
}

# Print the number of rows and columns in the joined dataset.
# dim() returns a vector containing row count and column count. ---------------------------------
cat("\nFull joined dataset dimensions:\n")
print(dim(movielens))

# summary() gives descriptive statistics for the rating variable.
# This is an initial exploratory data analysis step. ---------------------------------
cat("\nRating summary:\n")
print(summary(movielens$rating))

# Display the number of observations in each project dataset.
cat("\nedx dimensions:\n")
print(dim(edx))

cat("\nFinal holdout dimensions:\n")
print(dim(final_holdout_test))

rm(dl, ratings, movies, test_index, temp, movielens, removed)

############################################################
# 3. CREATE DATE VARIABLES
# I am demonstrating dates and times, data types, feature creation,
# data conversion and data validation here.
############################################################

# Unix timestamps represent seconds since 1970-01-01.
# as_datetime() converts these numeric values to date-time objects.
# UTC is specified so the conversion does not depend on local time zone. ---------------------------------
edx <- edx %>%
  mutate(
    rating_date = lubridate::as_datetime(timestamp, tz = "UTC"),
    
    # year() extracts the calendar year from the date-time variable.
    rating_year = lubridate::year(rating_date)
  )

# Apply the same date conversion to the final holdout data.
# This does not use the holdout ratings to fit or tune any model. ---------------------------------
final_holdout_test <- final_holdout_test %>%
  mutate(
    rating_date = lubridate::as_datetime(timestamp, tz = "UTC"),
    rating_year = lubridate::year(rating_date)
  )

# Verify the newly created date and year variables.
# For the development dataset ---------------------------------
head(edx %>%
       select(timestamp, rating_date, rating_year))

# For the final holdout dataset. ---------------------------------
head(final_holdout_test %>%
       select(timestamp, rating_date, rating_year))

# Check the structure and data types of the new variables.
# For the development dataset ---------------------------------
str(edx %>%
      select(timestamp, rating_date, rating_year))

# For the final holdout dataset. ---------------------------------
str(final_holdout_test %>%
      select(timestamp, rating_date, rating_year))

############################################################
# 4. EXPLORATORY DATA ANALYSIS
# I am demonstrating descriptive statistics, means, standard errors,
# data aggregation, and ggplot2 visualization here.
############################################################

# Count the number of observations at each rating value. ---------------------------------
rating_counts <- edx %>%
  count(rating, name = "number_of_ratings")

# ggplot() initializes a plot using the edx data.
# geom_col() displays the precomputed counts for each rating. ---------------------------------
rating_distribution_plot <- ggplot(
  rating_counts,
  aes(x = factor(rating), y = number_of_ratings)
) +
  geom_col() +
  labs(
    title = "Distribution of Movie Ratings",
    x = "Rating",
    y = "Number of ratings"
  ) +
  theme_minimal()

# ggsave() saves the plot as a PNG image for the report. ---------------------------------
ggsave(
  filename = file.path(output_dir, "rating_distribution.png"),
  plot = rating_distribution_plot,
  width = 7,
  height = 5,
  dpi = 300
)

# Print the plot ---------------------------------
print(rating_distribution_plot)

# Count the number of ratings received by each movie.
# group_by() creates groups by movieId; count() counts rows per group. ---------------------------------
movie_counts <- edx %>%
  count(movieId, name = "n_ratings")

# Plot the distribution of movie popularity.
# scale_x_log10() uses a logarithmic horizontal axis because
# movie rating counts can differ greatly in magnitude. ---------------------------------
movie_popularity_plot <- ggplot(
  movie_counts,
  aes(x = n_ratings)
) +
  geom_histogram(bins = 50) +
  scale_x_log10() +
  labs(
    title = "Distribution of Ratings per Movie",
    x = "Number of ratings per movie (log scale)",
    y = "Number of movies"
  ) +
  theme_minimal()

# Save the movie popularity plot. ---------------------------------
ggsave(
  filename = file.path(output_dir, "movie_popularity.png"),
  plot = movie_popularity_plot,
  width = 7,
  height = 5,
  dpi = 300
)

# Print the plot ---------------------------------
print(movie_popularity_plot)

# Aggregate ratings by the year in which users submitted them.
# mean() estimates the population mean using the observed sample.
# sd()/sqrt(n()) calculates the standard error of the sample mean. ---------------------------------
year_summary <- edx %>%
  group_by(rating_year) %>%
  summarize(
    average_rating = mean(rating),
    n_ratings = n(),
    standard_deviation = sd(rating),
    standard_error = standard_deviation / sqrt(n_ratings),
    .groups = "drop"
  ) %>%
  arrange(rating_year)

# Plot average rating by year.
# geom_errorbar() shows approximate 95% intervals using mean +/- 1.96 SE.
# These intervals are descriptive and do not account for dependence
# among multiple ratings from the same user. ---------------------------------
year_plot <- ggplot(
  year_summary,
  aes(x = rating_year, y = average_rating)
) +
  geom_line() +
  geom_point() +
  geom_errorbar(
    aes(
      ymin = average_rating - 1.96 * standard_error,
      ymax = average_rating + 1.96 * standard_error
    ),
    width = 0.15
  ) +
  labs(
    title = "Average Rating by Year Submitted",
    x = "Year of rating submission",
    y = "Average rating"
  ) +
  theme_minimal()

# Save the temporal plot. ---------------------------------
ggsave(
  filename = file.path(output_dir, "ratings_by_year.png"),
  plot = year_plot,
  width = 7,
  height = 5,
  dpi = 300
)

# Print the plot ---------------------------------
print(year_plot)

############################################################
# 5. CREATE A DEVELOPMENT TRAINING AND VALIDATION SPLIT
# I am demonstrating sampling, indexing, single validation split,
# and avoiding overtraining/data leakage here.
############################################################

# This split is created from edx. ---------------------------------
set.seed(755)

# Select approximately 20% of edx observations for validation.
# createDataPartition() stratifies the split using the rating variable. ---------------------------------
validation_index <- caret::createDataPartition(
  y = edx$rating,
  times = 1,
  p = 0.20,
  list = FALSE
)

# Use negative indexing to create the development training set. ---------------------------------
train_set <- edx[-validation_index, ]

# Use positive indexing to create the development validation set. ---------------------------------
validation_set <- edx[validation_index, ]

# Keep only validation movies found in the development training set. ---------------------------------
validation_set <- validation_set %>%
  semi_join(train_set, by = "movieId")

# Keep only validation users found in the development training set. ---------------------------------
validation_set <- validation_set %>%
  semi_join(train_set, by = "userId")

# Display training and validation dimensions for documentation. ---------------------------------
cat("\nDevelopment training dimensions:\n")
print(dim(train_set))

cat("\nDevelopment validation dimensions:\n")
print(dim(validation_set))


############################################################
# 6. DEFINE THE RMSE FUNCTION
# I am demonstrating defining functions, vectors, arithmetic,
# prediction, and model evaluation here.
# Validation RMSE is used to select the regularization parameter.
############################################################

# The two numeric vectors are as follows:
# true ratings (AKA observed ratings) and predicted ratings. ---------------------------------
RMSE <- function(true_ratings, predicted_ratings) {
  
  # Check that the vectors have the same number of observations. ---------------------------------
  if (length(true_ratings) != length(predicted_ratings)) {
    stop("True and predicted ratings must have equal lengths.")
  }
  
  # Check that predictions are not missing or infinite. ---------------------------------
  if (anyNA(predicted_ratings) ||
      any(!is.finite(predicted_ratings))) {
    stop("Predictions contain missing or non-finite values.")
  }
  
  # Subtract predictions from observations, square the errors,
  # calculate their mean, and take the square root. ---------------------------------
  return(sqrt(mean((true_ratings - predicted_ratings)^2)))
}


############################################################
# 7. MODEL 0: GLOBAL AVERAGE BASELINE
# I am demonstrating expected values, estimates, prediction,
# and loss functions here.
############################################################

# Estimate the overall mean rating using development training data.
# Estimates based on smaller samples generally have greater
# sampling uncertainty, assuming comparable variability.
# This is the least-squares constant prediction. ---------------------------------
global_mean <- mean(train_set$rating)

# rep() repeats the same estimated mean for every validation row. ---------------------------------
baseline_predictions <- rep(
  global_mean,
  nrow(validation_set)
)

# Calculate validation RMSE for the baseline. ---------------------------------
baseline_rmse <- RMSE(
  validation_set$rating,
  baseline_predictions
)

# Print the baseline result. ---------------------------------
cat("\nGlobal-average validation RMSE:\n")
print(baseline_rmse)


############################################################
# 8. MODEL 1: REGULARIZED MOVIE EFFECTS
# I am demonstrating grouped summaries, estimates, prediction,
# and regularization/shrinkage here.
# Regularization shrinks estimates toward zero to reduce the
# influence of noisy estimates based on limited observations.
# Too little regularization can cause overfitting.
# Too much regularization can suppress genuine differences.
############################################################

# Define a function that estimates the overall mean and movie effects. ---------------------------------
fit_movie_model <- function(data, lambda_movie) {
  
  # Estimate the overall mean using only the supplied training data.
  # Estimates based on smaller samples generally have greater
  # sampling uncertainty, assuming comparable variability. ---------------------------------
  mu <- mean(data$rating)
  
  # For each movie, calculate its sum of rating deviations from mu.
  # Divide by n() + lambda_movie to shrink estimates toward zero.
  # lambda_movie = 0 gives the unregularized movie-effect estimate. ---------------------------------
  movie_effects <- data %>%
    group_by(movieId) %>%
    summarize(
      b_i = sum(rating - mu) / (n() + lambda_movie),
      .groups = "drop"
    )
  
  # Return the estimates in a list so they can be used for prediction. ---------------------------------
  return(list(
    mu = mu,
    movie_effects = movie_effects,
    lambda_movie = lambda_movie
  ))
}

# Define a prediction function for the regularized movie model. ---------------------------------
predict_movie_model <- function(model, newdata) {
  
  # Keep the movie identifier and join the fitted movie effects. ---------------------------------
  predictions <- newdata %>%
    select(movieId) %>%
    left_join(model$movie_effects, by = "movieId") %>%
    
    # If a movie has no fitted effect, use zero effect. ---------------------------------
  mutate(
    b_i = replace_na(b_i, 0),
    
    # Predicted rating equals overall mean plus movie effect. ---------------------------------
    prediction = model$mu + b_i
  )
  
  # Return the prediction column as a numeric vector. ---------------------------------
  return(predictions$prediction)
}

# Define candidate regularization strengths to compare.
# This is a numeric vector of tuning parameter values. ---------------------------------
movie_lambda_grid <- c(0, 1, 5, 10, 20, 40)

# map_dfr() runs the model for every lambda and combines results
# into one data frame. This is a form of iterative functional programming. ---------------------------------
movie_results <- purrr::map_dfr(
  movie_lambda_grid,
  function(lambda_movie) {
    
    # Estimate movie effects using the current training data and lambda. ---------------------------------
    model <- fit_movie_model(train_set, lambda_movie)
    
    # Predict ratings for the same validation observations. ---------------------------------
    predictions <- predict_movie_model(model, validation_set)
    
    # Store the parameter and validation RMSE in one result row. ---------------------------------
    tibble(
      model = "Regularized movie effects",
      lambda_movie = lambda_movie,
      lambda_user = NA_real_,
      lambda_year = NA_real_,
      RMSE = RMSE(validation_set$rating, predictions)
    )
  }
)

# Arrange results from lowest to highest RMSE. ---------------------------------
movie_results <- movie_results %>%
  arrange(RMSE)

# Select the row with the smallest validation RMSE. ---------------------------------
best_movie_result <- movie_results %>%
  slice_min(RMSE, n = 1, with_ties = FALSE)

# Print the movie-model tuning results. ---------------------------------
cat("\nRegularized movie model results:\n")
print(movie_results)


############################################################
# 9. MODEL 2: REGULARIZED MOVIE AND USER EFFECTS
# I am demonstrating grouped estimates, residuals, prediction,
# model building, and regularization here.
# Regularization shrinks estimates toward zero to reduce the
# influence of noisy estimates based on limited observations.
# Too little regularization can cause overfitting.
# Too much regularization can suppress genuine differences.
############################################################

# Define a function to estimate movie and user effects.
# Estimates based on smaller samples generally have greater
# sampling uncertainty, assuming comparable variability. ---------------------------------
fit_regularized_model <- function(
    data,
    lambda_movie,
    lambda_user
) {
  
  # Calculate the overall average rating from training data. ---------------------------------
  mu <- mean(data$rating)
  
  # Estimate a regularized effect for each movie. ---------------------------------
  movie_effects <- data %>%
    group_by(movieId) %>%
    summarize(
      b_i = sum(rating - mu) / (n() + lambda_movie),
      .groups = "drop"
    )
  
  # Join each rating to its estimated movie effect.
  # The residual rating is rating - mu - b_i.
  # Average residual tendencies by user, with shrinkage. ---------------------------------
  user_effects <- data %>%
    left_join(movie_effects, by = "movieId") %>%
    group_by(userId) %>%
    summarize(
      b_u = sum(rating - mu - b_i) / (n() + lambda_user),
      .groups = "drop"
    )
  
  # Return all fitted components and tuning parameters. ---------------------------------
  return(list(
    mu = mu,
    movie_effects = movie_effects,
    user_effects = user_effects,
    lambda_movie = lambda_movie,
    lambda_user = lambda_user
  ))
}

# Define a function to predict ratings using both movie and user effects. ---------------------------------
predict_regularized_model <- function(model, newdata) {
  
  # Join validation/test rows to the fitted movie and user effects. ---------------------------------
  predictions <- newdata %>%
    select(movieId, userId) %>%
    left_join(model$movie_effects, by = "movieId") %>%
    left_join(model$user_effects, by = "userId") %>%
    
    # Replace missing effects with zero as a fallback. ---------------------------------
  mutate(
    b_i = replace_na(b_i, 0),
    b_u = replace_na(b_u, 0),
    
    # Add the overall mean, movie effect, and user effect. ---------------------------------
    prediction = model$mu + b_i + b_u
  )
  
  # Return predictions as a numeric vector. ---------------------------------
  return(predictions$prediction)
}

# Define candidate movie regularization values. ---------------------------------
lambda_movie_grid <- c(1, 10, 40)

# Define candidate user regularization values. ---------------------------------
lambda_user_grid <- c(1, 10, 40)

# expand_grid() creates all combinations of the two parameters.
# This creates a small grid of nine candidate models. ---------------------------------
regularized_grid <- tidyr::expand_grid(
  lambda_movie = lambda_movie_grid,
  lambda_user = lambda_user_grid
)

# pmap_dfr() passes each row of the tuning grid to the function.
# Each combination is fitted and evaluated on the same validation set. ---------------------------------
regularized_results <- purrr::pmap_dfr(
  regularized_grid,
  function(lambda_movie, lambda_user) {
    
    # Fit the regularized model on development training data. ---------------------------------
    model <- fit_regularized_model(
      train_set,
      lambda_movie,
      lambda_user
    )
    
    # Predict the ratings in the validation set. ---------------------------------
    predictions <- predict_regularized_model(
      model,
      validation_set
    )
    
    # Save the two tuning parameters and validation RMSE. ---------------------------------
    tibble(
      model = "Regularized movie and user effects",
      lambda_movie = lambda_movie,
      lambda_user = lambda_user,
      lambda_year = NA_real_,
      RMSE = RMSE(validation_set$rating, predictions)
    )
  }
)

# Sort models by validation RMSE and select the best combination. ---------------------------------
regularized_results <- regularized_results %>%
  arrange(RMSE)

best_regularized_result <- regularized_results %>%
  slice_min(RMSE, n = 1, with_ties = FALSE)

# Print the tuning results and selected parameter combination. ---------------------------------
cat("\nRegularized movie and user model results:\n")
print(regularized_results)


############################################################
# 10. MODEL 3: ADD A REGULARIZED RATING-YEAR EFFECT
# I am demonstrating dates/times, feature engineering, aggregation,
# prediction, and regularization here.
# Regularization shrinks estimates toward zero to reduce the
# influence of noisy estimates based on limited observations.
# Too little regularization can cause overfitting.
# Too much regularization can suppress genuine differences.
############################################################

# Define a function that estimates movie, user, and year effects.
# Estimates based on smaller samples generally have greater
# sampling uncertainty, assuming comparable variability. ---------------------------------
fit_time_model <- function(
    data,
    lambda_movie,
    lambda_user,
    lambda_year
) {
  
  # Extract rating-submission year from Unix timestamp.
  # The timestamp is converted to UTC date-time first. ---------------------------------
  data <- data %>%
    mutate(
      rating_year = lubridate::year(
        lubridate::as_datetime(timestamp, tz = "UTC")
      )
    )
  
  # Estimate the global mean from the supplied training observations. ---------------------------------
  mu <- mean(data$rating)
  
  # Estimate regularized movie effects. ---------------------------------
  movie_effects <- data %>%
    group_by(movieId) %>%
    summarize(
      b_i = sum(rating - mu) / (n() + lambda_movie),
      .groups = "drop"
    )
  
  # Estimate regularized user effects after accounting for movie effects. ---------------------------------
  user_effects <- data %>%
    left_join(movie_effects, by = "movieId") %>%
    group_by(userId) %>%
    summarize(
      b_u = sum(rating - mu - b_i) / (n() + lambda_user),
      .groups = "drop"
    )
  
  # Estimate a common rating-year effect after accounting for
  # the global mean, movie effect, and user effect. ---------------------------------
  year_effects <- data %>%
    left_join(movie_effects, by = "movieId") %>%
    left_join(user_effects, by = "userId") %>%
    group_by(rating_year) %>%
    summarize(
      c_t = sum(rating - mu - b_i - b_u) / (n() + lambda_year),
      .groups = "drop"
    )
  
  # Return all estimated components and tuning parameters. ---------------------------------
  return(list(
    mu = mu,
    movie_effects = movie_effects,
    user_effects = user_effects,
    year_effects = year_effects,
    lambda_movie = lambda_movie,
    lambda_user = lambda_user,
    lambda_year = lambda_year
  ))
}

# Define a function to predict ratings using all three effects. ---------------------------------
predict_time_model <- function(model, newdata) {
  
  # Derive rating year for each new observation.
  # This uses its timestamp, not its observed rating. ---------------------------------
  predictions <- newdata %>%
    mutate(
      rating_year = lubridate::year(
        lubridate::as_datetime(timestamp, tz = "UTC")
      )
    ) %>%
    
    # Retain the keys needed to join the fitted effects. ---------------------------------
  select(movieId, userId, rating_year) %>%
    
    # Join the movie, user, and year estimates from the fitted model. ---------------------------------
  left_join(model$movie_effects, by = "movieId") %>%
    left_join(model$user_effects, by = "userId") %>%
    left_join(model$year_effects, by = "rating_year") %>%
    
    # Use zero for an effect not represented in the training data. ---------------------------------
  mutate(
    b_i = replace_na(b_i, 0),
    b_u = replace_na(b_u, 0),
    c_t = replace_na(c_t, 0),
    
    # Add the estimated components to produce each prediction. ---------------------------------
    prediction = model$mu + b_i + b_u + c_t
  )
  
  # Return only the predicted ratings. ---------------------------------
  return(predictions$prediction)
}

# Define candidate year regularization strengths. ---------------------------------
year_lambda_grid <- c(1, 5, 20, 80)

# Tune the year effect while holding the best movie and user
# regularization parameters from Model 2 fixed. ---------------------------------
year_results <- purrr::map_dfr(
  year_lambda_grid,
  function(lambda_year) {
    
    # Fit the time-aware model using development training data. ---------------------------------
    model <- fit_time_model(
      train_set,
      best_regularized_result$lambda_movie,
      best_regularized_result$lambda_user,
      lambda_year
    )
    
    # Predict the development validation observations. ---------------------------------
    predictions <- predict_time_model(model, validation_set)
    
    # Save the parameter and validation RMSE. ---------------------------------
    tibble(
      model = "Regularized movie, user and year effects",
      lambda_movie = best_regularized_result$lambda_movie,
      lambda_user = best_regularized_result$lambda_user,
      lambda_year = lambda_year,
      RMSE = RMSE(validation_set$rating, predictions)
    )
  }
)

# Sort the temporal model results by validation RMSE. ---------------------------------
year_results <- year_results %>%
  arrange(RMSE)

# Print the temporal model tuning results. ---------------------------------
cat("\nRegularized movie, user and year model results:\n")
print(year_results)


############################################################
# 11. COMPARE ALL CANDIDATE MODELS
# I am demonstrating sorting, aggregation, prediction evaluation,
# and selecting models using validation rather than test data here.
############################################################

# Create a one-row data frame for the global-average baseline. ---------------------------------
baseline_result <- tibble(
  model = "Global average",
  lambda_movie = NA_real_,
  lambda_user = NA_real_,
  lambda_year = NA_real_,
  RMSE = baseline_rmse
)

# bind_rows() combines the baseline and all tuned model results.
# arrange() sorts them from lowest to highest validation RMSE. ---------------------------------
validation_model_comparison <- bind_rows(
  baseline_result,
  movie_results,
  regularized_results,
  year_results
) %>%
  arrange(RMSE)

# Plot validation RMSE comparative models. ---------------------------------

validation_rmse_plot <- ggplot(
  validation_model_comparison,
  aes(
    x = reorder(model, RMSE),
    y = RMSE
  )
) +
  geom_col() +
  coord_flip() +
  labs(
    title = "Validation RMSE by Recommendation Model",
    subtitle = "Lower RMSE indicates better validation performance",
    x = "Recommendation Model",
    y = "Validation RMSE"
  ) +
  theme_minimal()

# Save plot for the report ---------------------------------
ggsave(
  file.path(output_dir, "validation_rmse_comparison.png"),
  plot = validation_rmse_plot,
  width = 8,
  height = 5,
  dpi = 300
)

# Display in RStudio Plots window. ---------------------------------
print(validation_rmse_plot)

# Print the full validation comparison table. ---------------------------------
cat("\nValidation model comparison (lower RMSE is better):\n")
print(validation_model_comparison, n = Inf)

# Save the validation results to a CSV file.
# write_csv() exports a tidy data frame to a comma-separated file. ---------------------------------
readr::write_csv(
  validation_model_comparison,
  file.path(output_dir, "validation_model_comparison.csv")
)

# slice_min() selects the candidate with the smallest validation RMSE.
# This selection uses only validation results from edx. ---------------------------------
best_candidate <- validation_model_comparison %>%
  slice_min(RMSE, n = 1, with_ties = FALSE)

# Store the selected model's name for the final refitting step. ---------------------------------
selected_model_name <- best_candidate$model

# Display the selected model and its validation performance. ---------------------------------
cat("\nSelected model based on validation RMSE:\n")
print(best_candidate)


############################################################
# 12. REFIT THE SELECTED MODEL USING ALL edx
# I am demonstrating fitting a final predictive model and avoiding
# use of the final holdout set during model development here.
############################################################

# The final model is now refitted using all available edx ratings.
# The validation split has served its purpose: model selection.
# The final holdout ratings are not supplied to any fitting function. ---------------------------------

# Use if/else logic to fit whichever candidate won validation. ---------------------------------
if (selected_model_name == "Global average") {
  
  # Recalculate the global mean using all edx ratings. ---------------------------------
  final_model <- list(
    model_type = "Global average",
    mu = mean(edx$rating)
  )
  
  # Predict the same global mean for every final holdout row. ---------------------------------
  final_predictions <- rep(
    final_model$mu,
    nrow(final_holdout_test)
  )
  
} else if (selected_model_name == "Regularized movie effects") {
  
  # Refit the movie model using all edx rows and selected lambda. ---------------------------------
  final_model <- fit_movie_model(
    edx,
    best_candidate$lambda_movie
  )
  
  # Generate predictions for final_holdout_test. ---------------------------------
  final_predictions <- predict_movie_model(
    final_model,
    final_holdout_test
  )
  
} else if (
  selected_model_name == "Regularized movie and user effects"
) {
  
  # Refit the movie/user model using all edx rows and selected lambdas. ---------------------------------
  final_model <- fit_regularized_model(
    edx,
    best_candidate$lambda_movie,
    best_candidate$lambda_user
  )
  
  # Generate holdout predictions using the fitted effects. ---------------------------------
  final_predictions <- predict_regularized_model(
    final_model,
    final_holdout_test
  )
  
} else if (
  selected_model_name == "Regularized movie, user and year effects"
) {
  
  # Refit the time-aware model using all edx rows and selected lambdas. ---------------------------------
  final_model <- fit_time_model(
    edx,
    best_candidate$lambda_movie,
    best_candidate$lambda_user,
    best_candidate$lambda_year
  )
  
  # Generate final holdout predictions using movie, user, and year effects. ---------------------------------
  final_predictions <- predict_time_model(
    final_model,
    final_holdout_test
  )
  
} else {
  
  # Stop if the selected model name does not match a known model. ---------------------------------
  stop("Unrecognized selected model.")
}


############################################################
# 13. FINAL HOLDOUT EVALUATION
# I am demonstrating prediction, residuals, RMSE, and final assessment here.
############################################################

# Calculate RMSE between the actual final holdout ratings and predictions.
# This is the only point in the workflow where holdout ratings are used
# to evaluate model performance. ---------------------------------
final_rmse <- RMSE(
  final_holdout_test$rating,
  final_predictions
)

# Create a table containing identifiers, actual ratings, and predictions.
# The actual rating is included for auditing and evaluation output. ---------------------------------
final_holdout_predictions <- final_holdout_test %>%
  transmute(
    userId,
    movieId,
    title,
    actual_rating = rating,
    predicted_rating = final_predictions
  )

# Assemble the final model name, validation RMSE, holdout RMSE,
# and selected regularization parameters into one summary table. ---------------------------------
final_metrics <- tibble(
  selected_model = selected_model_name,
  validation_RMSE = best_candidate$RMSE,
  final_holdout_RMSE = final_rmse,
  lambda_movie = best_candidate$lambda_movie,
  lambda_user = best_candidate$lambda_user,
  lambda_year = best_candidate$lambda_year
)

# Print the final selected model. ---------------------------------
cat("\nFinal selected model:\n")
print(selected_model_name)

# Print the final holdout RMSE required by the project rubric. ---------------------------------
cat("\nFinal holdout RMSE:\n")
print(final_rmse)

# Print the full final metrics table. ---------------------------------
print(final_metrics)


############################################################
# 14. EXPORT PROJECT OUTPUTS
# I am demonstrating writing files, reproducibility, and reporting here.
############################################################

# Save the final predictions as a CSV file. ---------------------------------
readr::write_csv(
  final_holdout_predictions,
  file.path(output_dir, "final_holdout_predictions.csv")
)

# Save the final metrics as a CSV file. ---------------------------------
readr::write_csv(
  final_metrics,
  file.path(output_dir, "final_model_metrics.csv")
)

# saveRDS() stores the fitted R model object for later reuse. ---------------------------------
saveRDS(
  final_model,
  file.path(output_dir, "final_model.rds")
)

# Display the full path where the generated files were saved. ---------------------------------
cat("\nProject outputs saved to:\n")
cat(
  normalizePath(output_dir, winslash = "/", mustWork = TRUE),
  "\n"
)


############################################################
# END
############################################################