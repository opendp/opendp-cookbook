# # Estimate a covariance matrix from paired scores
#
# Do people who score higher on one quiz tend to score higher on a second quiz?
# We can estimate how the scores vary together, then fit a line to the same
# noisy estimates without asking for another release.
#
# This example adapts the two-variable case from the
# [SmartNoise covariance notebook](https://github.com/opendp/smartnoise-samples/blob/master/analysis/covariance.ipynb).
# It assumes a **public, fixed class size of at least two** and **one complete pair of integer
# scores per person**. Both quizzes are graded out of ten.

import random
from math import sqrt

import opendp.prelude as dp
import polars as pl

dp.enable_features("contrib")

# ## Generate paired scores
#
# The seed fixes the synthetic scores. OpenDP draws fresh noise on each run.

# +
n = 1_000
rng = random.Random(42)
first = [rng.randint(0, 10) for _ in range(n)]
second = [min(10, max(0, x + rng.randint(-3, 3))) for x in first]
raw_scores = pl.DataFrame(
    {"first": first, "second": second}, schema={"first": pl.UInt8, "second": pl.UInt8}
)
# -

# ## Release five sums together
#
# The raw scores fit in an unsigned byte, but the centered scores do not.
# For example, subtracting 5 from 0 should give -5. In a UInt8 column,
# Polars gives 251 instead. Clip the scores to the quiz range and convert
# them to signed integers before creating the context.
#
# Subtracting the public midpoint preserves covariance and shrinks the
# range of the products. Each centered score lies in [-5, 5], its square
# in [0, 25], and the product in [-25, 25].
#
# Replacing one person's pair can change both scores in one row. The row
# limit comes from the public class size. Choose the privacy budget for your
# application. Here the five sums share a total budget of epsilon = 1.
# `summarize()` previews the noise scales. Only `release()` spends the budget.

# +
scores = raw_scores.select(pl.col("first", "second").clip(0, 10).cast(pl.Int64))
context = dp.Context.compositor(
    data=scores.lazy(),
    privacy_unit=dp.unit_of(changes=1),
    privacy_loss=dp.loss_of(epsilon=1.0),
    margins=[dp.polars.Margin(max_length=n)],
    split_evenly_over=1,
)
x = pl.col("first") - 5
y = pl.col("second") - 5
query = context.query().select(
    sx=x.dp.sum((-5, 5)),
    sy=y.dp.sum((-5, 5)),
    sxx=(x * x).dp.sum((0, 25)),
    syy=(y * y).dp.sum((0, 25)),
    sxy=(x * y).dp.sum((-25, 25)),
)
print(query.summarize())
sums = query.release().collect().row(0, named=True)
# -

# ## Build the sample covariance matrix
#
# The off-diagonal entry is the estimated sample covariance:
#
# $$s_{xy} = \frac{\sum_i x_i y_i - (\sum_i x_i)(\sum_i y_i)/n}{n-1}.$$
#
# Substituting the same variable twice gives the two variances. Use only the
# released sums and public size here. Subtracting the midpoint above did not
# remove the need to account for the sample means.


def covariance_matrix(n, sx, sy, sxx, syy, sxy):
    var_x = (sxx - sx * sx / n) / (n - 1)
    var_y = (syy - sy * sy / n) / (n - 1)
    cov = (sxy - sx * sy / n) / (n - 1)
    return ((var_x, cov), (cov, var_y))


matrix = covariance_matrix(n, **sums)
print(matrix)

# ## Can we use these estimates?
#
# Noise can make a variance negative or put the correlation outside [-1, 1].
# Check the variances and determinant before computing the correlation and
# the slope of the second score on the first (with an intercept).
# Passing this check does not guarantee accuracy. The slope can be unstable
# when the first variance is near zero.

# +
(var_x, cov), (_, var_y) = matrix
if var_x > 0 and var_y > 0 and cov * cov <= var_x * var_y:
    print("Correlation:", cov / sqrt(var_x * var_y))
    print("Slope:", cov / var_x)
else:
    print("Skipping correlation and slope for this release.")
# -

# Both calculations use the same five noisy sums. If the check fails, keep
# that outcome. Repeating the private query would spend more privacy budget.
