# WTI forecast using the rolling futures quote

Run `python -m model_v2.experiment` from the project root after downloading Yahoo futures as described in the main README. The run writes forecasts.csv and scores.csv here.

The forecast starts with the same-day Yahoo CL=F close and adds a ridge regression estimate of the difference between that quote and the WTI spot price 20 trading days later. It assumes both origin prices are available when the forecast is issued. Three candidate specifications were compared across six annual expanding-window folds (2018 through 2023), using only training labels available before each fold. The lowest average fold MAE came from using just the futures-minus-spot spread. The correction is fitted on pre-2024 training data and held fixed throughout validation and test.

On the 229 test origins the model achieved $8.33/barrel MAE versus $8.68 for the change-feature LSTM and $8.40 for the futures quote alone. On the 395 validation origins the change-feature LSTM led at $3.93 versus $4.02 for this model. On the 20 validation origins with cached LLM forecasts, MAE was $3.62 for this model, $3.75 for the LLM, and $3.59 for the change-feature LSTM.

The futures and persistence test results were known before this experiment. Daily 20-day forecast horizons overlap, so these results describe two historical periods and do not establish a consistent future advantage.
