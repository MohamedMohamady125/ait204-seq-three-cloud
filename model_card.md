# Model Card: 24-Hour Temperature Forecaster

## Model details
- **Task:** Given the last 72 hourly temperatures, forecast the next
  24 hourly temperatures (degrees Celsius).
- **Serving model:** a single hand-written scaled dot-product
  self-attention block over sinusoidally position-encoded hourly
  embeddings, mean-pooled into an MLP head. Chosen for serving because
  its attention matrix is the explanation the customer asked for.
- **Baseline:** a single-layer LSTM with the same head, trained under
  the identical budget. On the held-out test years the LSTM is in fact
  slightly more accurate (MAE 1.91 C vs 2.05 C); both numbers are in
  the runs table and the Baseline vs. Attention tab.
- **Developed for:** CST-435 (Search Engines and Data Mining), as a
  teaching demo of sequence models and attention explainability.

## Intended use
Help a campus events team eyeball the next 24 hours and understand
which past hours the model consulted. It is a pedagogical tool. It is
not a substitute for a professional weather service and must not be
the sole input to any safety-relevant decision.

## Training data
The Jena Climate dataset (Max Planck Institute for Biogeochemistry):
temperature readings from one station in Jena, Germany, 2009 to 2016,
subsampled to hourly. Chronological split: first 70% train, next 15%
validation, last 15% test, stored in the Supabase sequences table.

## Evaluation
Test MAE and RMSE over all 24 forecast hours, computed on the final
15% of the timeline (data strictly after everything the models saw in
training) and persisted to the runs table.

## Uncertainty, stated plainly
- The model shows: a point forecast per hour and the attention weights
  behind it.
- The model hides: any error bar. The test MAE of about 2 C is an
  average; errors during fast weather transitions are several times
  larger (see the Failure Gallery). A production version needs
  confidence intervals and a climatology fallback before anyone plans
  an outdoor event on it.

## Limitations
- One station, one variable. The model knows nothing about pressure,
  wind, season context beyond 72 hours, or any other location.
- Fronts and regime changes inside the forecast horizon are invisible
  in the input window; those are exactly the failures in the gallery.
- Attention weights explain what the model consulted, not whether it
  was right to consult it.

## Privacy and data handling
Inputs are hashed (SHA-256) before logging; the predictions table
stores the hash, the forecast, and the attention vector, which is what
the weekly review needs. For this public demo the corpus itself is
weather data with no personal information. The same schema pointed at
personal text would log only hashes, never raw inputs.
