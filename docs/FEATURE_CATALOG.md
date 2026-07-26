# Feature Catalog

## Literal trajectory metrics

`transaction_count`, `transaction_amount_flow`,
`absolute_transaction_amount_flow`, `transaction_amount_mean`,
`transaction_amount_median_of_base_interval_medians`,
`transaction_amount_standard_deviation`, `interarrival_time_mean_seconds`,
`interarrival_time_median_of_base_interval_medians_seconds`, and
`interarrival_time_standard_deviation_seconds`.

Counts, sums, means, and variances are exact under the interval contract.
Medians are explicitly medians of base-interval medians.

## Decayed trajectory metrics

The same count/flow/mean/std families use an exponential half-life. Effective
sample-size columns expose the concentration of weighted support. Literal and
decayed metrics are not interchangeable.

## Dispersion and structure

- amount and IAT coefficients of variation;
- base-interval count variance and Fano factor;
- observed and possible base-interval counts;
- weighted support, availability, and degeneracy indicators.

Signed-amount CV is calculated against the absolute mean denominator and should
remain experimental when the mean is close to zero.

## Historical context

For each named reference window and reference metric:

- weighted support mass;
- availability and degeneracy flags;
- weighted historical mean;
- weighted historical standard deviation;
- standardized deviation;
- amount and IAT meta-volatility.

## Cross-window dynamics

Velocity compares short and long rates. Acceleration compares short/medium
relative growth with medium/long relative growth and avoids the algebraic
cancellation of a shared long denominator.

## Static segment descriptors

History span, transaction and active-time support, channel count, signed and
absolute flow, amount moments and quantiles, IAT moments and quantiles, terminal
IAT, and transaction frequencies.

## Scientific sequence descriptors

For regular count, signed-flow, and absolute-flow sequences:

- Sample Entropy;
- Lomb–Scargle peak power, peak period, mean power, and peak-to-mean ratio;
- optional Welch equivalents;
- detection value, equal-duration historical mean/std, standardized deviation,
  ratio, and log shift.

Lomb–Scargle remains the canonical repository spectral method; Welch is a
regular-grid comparator.
