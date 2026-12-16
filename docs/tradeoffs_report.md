# Trade-offs Report

| Feature family | Benefit | Risk / limitation |
|---|---|---|
| Date components | Captures time-of-day and weekday patterns | Calendar patterns may shift over time |
| Cyclical encodings | Represents midnight/week wrap-around smoothly | Can be redundant with raw components |
| Ratios | Normalizes amount/distance by item count | Requires non-zero denominators |
| Interactions | Captures combined operational effects | May add noise or overfit |
| Courier proxy | Represents an experience-related effect | Simplifies real courier behavior |
| Random Forest comparison | Captures nonlinear relationships | Model results depend on split and seed |

A higher holdout R-squared is evidence only for this synthetic holdout. Validate with cross-validation and time-based splits on real chronological delivery data before claiming production improvement.
