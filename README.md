# Damped Oscillator: Baseline vs Linear Regression

A small scientific machine-learning experiment that compares a persistence baseline with a linear regression model for one-step-ahead prediction of a synthetic damped oscillation.

The experiment focuses on building a reproducible workflow: generating a signal, creating sliding-window samples, splitting data chronologically, fitting preprocessing on training data only, and evaluating both methods on held-out time segments.

## Research question

Can a linear regression model using recent signal history predict the next point of a deterministic damped oscillator more accurately than a simple persistence baseline?

## Signal

The synthetic signal is defined as:

\[
x(t) = e^{-0.1t}\cos(2t)
\]

where the amplitude decays exponentially while the signal oscillates.

- Sampling interval: 0.1 time units
- Duration: 100 time units
- Number of signal samples: 1,000
- Sliding-window size: 5 observations
- Prediction task: predict the next observation

## Methods

### 1. Sliding-window dataset

Each model input contains the five preceding observations, and the target is the next observation:

```text
Input:  [x(t-5), x(t-4), x(t-3), x(t-2), x(t-1)]
Target: x(t)
```

This produces 995 input-target examples.

### 2. Chronological split

Examples are assigned according to their target time index. The time order is preserved; the data is not randomly shuffled.

| Partition | Target indices | Examples |
|---|---:|---:|
| Training | 5–599 | 595 |
| Development | 600–799 | 200 |
| Final test | 800–999 | 200 |

Earlier observations can be used as historical input context for a later prediction. No future target values are used as input features.

### 3. Models

- **Persistence baseline:** predicts the next value using the most recent observed value.
- **Linear regression:** uses the five-value history window as input. A pipeline applies `StandardScaler` followed by `LinearRegression`.

The scaler and regression model are fitted using the training partition only. The fitted pipeline is then used unchanged for development and final-test predictions.

### 4. Evaluation

The notebook reports Mean Absolute Error (MAE):

```text
MAE = mean(abs(actual - predicted))
```

Lower MAE indicates smaller average absolute prediction error.

## Results

The following values are from the notebook's recorded run:

| Method | Development MAE | Final test MAE |
|---|---:|---:|
| Persistence | 1.404143e-04 | 1.837727e-05 |
| Linear Regression | 6.923707e-18 | 1.632615e-18 |

On this synthetic signal, linear regression achieves a much lower MAE than persistence. Its reported error is extremely close to floating-point precision.

## Interpretation

The result is plausible for this particular signal. A uniformly sampled damped cosine follows a second-order linear recurrence, so its next value can be expressed as a linear combination of preceding values. A linear model given a history window can therefore learn this relationship.

This is a controlled demonstration, **not evidence that the same performance will generalize to noisy measurements or real physical systems**.

## Limitations

- The signal is synthetic, deterministic, and noise-free.
- Only one signal form and sampling interval are evaluated.
- The experiment does not test robustness to measurement noise, parameter changes, missing observations, or distribution shift.
- Near-zero error should be interpreted in the context of this exact signal and numerical precision.

## Repository contents

```text
damped_oscillator_baseline/
├── README.md
└── damped_oscillator_baseline.ipynb
```

## Run the notebook

Open `damped_oscillator_baseline.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab and run the cell from top to bottom.

Install the dependencies if needed:

```bash
pip install numpy pandas matplotlib scikit-learn
```

The notebook generates the signal, trains and evaluates both methods, prints the MAE comparison, and plots the predictions on the final test segment. It also saves the prediction plot as `prediction_comparison.png` in the notebook's working directory.

## Tools

- Python
- NumPy
- Pandas
- Matplotlib
- scikit-learn
- Jupyter Notebook / Google Colab

## Learning outcomes

- Constructing time-series datasets with sliding windows
- Preserving temporal order during evaluation
- Comparing a learned model with a simple baseline
- Avoiding preprocessing leakage by fitting the scaler on training data only
- Interpreting strong results cautiously and documenting experimental limitations
