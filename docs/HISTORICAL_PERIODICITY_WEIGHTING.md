# Historical Periodicity Weighting: Decomposed Cyclic-Kernel Contract

## 1. Purpose

The detection trajectory contains one feature state for every base-interval
endpoint in the event-anchor-relative detection horizon.  A historical reference
must answer a precise question:

> Given the calendar position of this detection endpoint, what distribution of
> equal-width historical metric states is most comparable?

The reference must not be restricted to one exact joint slot such as
`weekday × time-of-day`.  Billing, payroll, shopping, and account-usage patterns
may be similar for different reasons.  A historical state can be useful because
it occurred at a similar hour, weekday, ordinal week of month, week of year, or
month of year.  Those explanations must be allowed to contribute independently.

## 2. Canonical calendar coordinates

Every detection and historical state timestamp is decomposed into zero-based
cyclic coordinates:

| Coordinate | Domain | Interpretation |
|---|---:|---|
| `subhour_slot` | `0..slots_per_hour-1` | Base-interval position inside an hour |
| `hour_of_day` | `0..23` | Clock hour |
| `weekday` | `0..6` | Monday through Sunday |
| `ordinal_week_of_month` | `0..4` | Days 1-7, 8-14, 15-21, 22-28, 29-31 |
| `week_of_year` | `0..52` | ISO week 1-53 represented zero-based |
| `month_of_year` | `0..11` | January through December |

The ordinal week of month is intentionally not an ISO-week calculation.  It is
a billing-cycle coordinate: first-week, second-week, and month-end behaviour can
be compared across calendar months.

## 3. Circular distance

For a component with period `P`, detection value `d`, and historical value `h`:

```text
direct_distance = abs(d - h)
circular_distance = min(direct_distance, P - direct_distance)
```

Consequently:

```text
hour 23 is one unit from hour 0
Sunday is one unit from Monday
December is one unit from January
ISO week 53 is one unit from ISO week 1
```

## 4. Component-wise Gaussian kernels

For calendar component `c` with bandwidth `b_c`:

```text
K_c(d_c, h_c) = exp(-0.5 * (circular_distance / b_c)^2)
```

For each detection component value, raw similarities are normalised across all
possible historical values of that component:

```text
P_c(d_c, h_c) = K_c(d_c, h_c) / sum_v K_c(d_c, v)
```

Therefore every component kernel is a probability distribution over its wrapped
historical coordinate.

## 5. Calendar-component authority

Each component receives an explicit authority weight `alpha_c`.  Active weights
are normalised to sum to one.  Repository defaults are:

```text
subhour slot             0.10
hour of day              0.25
weekday                  0.25
ordinal week of month    0.15
week of year             0.15
month of year            0.10
```

These are policy defaults, not universal truths.  They should be logged with the
model run and evaluated empirically.

## 6. Additive historical weight

For one detection state `d` and historical state `h`:

```text
w(d, h) = sum_c alpha_c * P_c(d_c, h_c)
```

This additive form is deliberate.  A product kernel would strongly penalise a
historical state that differs on any one coordinate.  The additive kernel allows
separate calendar explanations to coexist.  A state can be useful because it is
a good weekday analogue even when it is not in the same month.

The final reference distribution is normalised by its effective sum of weights,
so the weights over available historical observations sum to one.

## 7. Sufficient-statistic factorisation

A direct implementation would join every detection state to every historical
state.  The engine avoids that Cartesian expansion by using distributivity:

```text
sum_h w(d,h) * x_h
= sum_c alpha_c * sum_h P_c(d_c,h_c) * x_h
```

History is therefore reduced independently by calendar component and coordinate
value into:

```text
count
sum
sum of squares
```

for every metric and named history window.  Each detection state is expanded
only six times—once per component—and then joined to small finite kernel
matrices and compact historical profiles.

This is equivalent to multiplying wrapped calendar-kernel matrices by vectors
of historical sufficient statistics.

## 8. Weighted moments

For metric `x`:

```text
sum_w   = sum_h w_h
sum_wx  = sum_h w_h * x_h
sum_wx2 = sum_h w_h * x_h^2

weighted_mean = sum_wx / sum_w
weighted_variance = max(0, sum_wx2 / sum_w - weighted_mean^2)
weighted_std = sqrt(weighted_variance)
```

The detection standardized deviation is:

```text
z = (current_metric - weighted_mean) / weighted_std
```

## 9. Diagnostic table

`periodicity_weighting_diagnostics()` exposes one row for every:

```text
detection state
× calendar component
× wrapped historical coordinate value
```

It includes:

```text
circular distance
component authority
raw kernel similarity
normalised kernel probability
historical profile support
historical slot metric mean
historical slot metric second moment
effective observation weight
weighted metric contribution
weighted metric squared contribution
```

The final weighted mean and second moment can be reconstructed exactly as:

```text
mean = sum(weighted_metric_contribution) / sum(effective_observation_weight)
second_moment = sum(weighted_metric_squared_contribution) / sum(effective_observation_weight)
variance = max(0, second_moment - mean^2)
```

Version 3 also emits weighted support mass, availability, and degeneracy flags.
No support produces null mean/std/z. Materially zero standard deviation produces
a null z-score rather than an epsilon-amplified anomaly.

## 10. Interpretation and research extensions

The default kernel is additive and hand-weighted.  Future experiments can test:

* learned component authorities constrained to a simplex;
* outcome-independent cross-validation of bandwidths;
* separate kernels by channel or metric-window width;
* holiday, salary-cycle, or institution-specific calendar coordinates;
* interaction terms such as `weekday × hour`, added as explicit additional
  components rather than silently replacing the marginal coordinates; and
* low-rank tensor or Fourier representations for larger calendar vocabularies.

Any learned or expanded kernel remains part of the feature contract and must be
versioned with historical feature materialisation and model training.
