# # Estimate cross-covariance between two sets of scores
#
# How do scores on two entrance tests vary with scores on three final exams?
# Each of the six pairs has a sample covariance. Put the entrance tests in
# rows and the final exams in columns. This gives us a rectangular table,
# without asking for any pairs of scores from the same testing period.
#
# This is the cross-covariance example from the
# [SmartNoise tutorial](https://github.com/opendp/smartnoise-samples/blob/master/analysis/covariance.ipynb)
# adapted to fictional exam scores. We assume a **fixed, public cohort size**
# of at least two. Each person has one complete row of five integer scores.
# Pair scores by person before starting. Sorting each column separately
# would change the pairs, even though it preserves every column's mean.

import random

import opendp.prelude as dp
import polars as pl

dp.enable_features("contrib")

# ## Make a fictional cohort
#
# Each score is out of ten. In this example, writing tends to track reading,
# and algebra tends to track math. Science depends on both entrance tests.

# +
n = 3_000
rng = random.Random(42)
entrance = ["reading", "math"]
finals = ["writing", "algebra", "science"]


def exam(score):
    return min(10, max(0, score + rng.randint(-2, 2)))


reading = [rng.randint(0, 10) for _ in range(n)]
math = [rng.randint(0, 10) for _ in range(n)]
scores = pl.DataFrame(
    {
        "reading": reading,
        "math": math,
        "writing": [exam(r) for r in reading],
        "algebra": [exam(m) for m in math],
        "science": [exam((r + m) // 2) for r, m in zip(reading, math)],
    }
)
# -

# ## Release five sums and six sums of products
#
# Subtracting a public constant preserves covariance. Centering the scores
# at five keeps each value in [-5, 5] and each product in [-25, 25].
# Use signed integers so that a low score can become negative.
#
# Replacing one person's row can change all eleven sums. We give the
# **whole query** a budget of epsilon = 1. Preview the noise scales before
# releasing the sums once. A product can change by up to 50 when we
# replace a row. A single score can change by at most 10. Look for the
# difference between their noise scales below.

# +
centered = scores.select(pl.all().clip(0, 10).cast(pl.Int64) - 5)
context = dp.Context.compositor(
    data=centered.lazy(),
    privacy_unit=dp.unit_of(changes=1),
    privacy_loss=dp.loss_of(epsilon=1.0),
    margins=[dp.polars.Margin(max_length=n)],
    split_evenly_over=1,
)
totals = {name: pl.col(name).dp.sum((-5, 5)) for name in entrance + finals}
products = {
    f"{x}_{y}": (pl.col(x) * pl.col(y)).dp.sum((-25, 25))
    for x in entrance
    for y in finals
}
query = context.query().select(**totals, **products)
with pl.Config(tbl_rows=11):
    print(query.summarize())
sums = query.release().collect().row(0, named=True)
# -

# ## Read the table
#
# For each pair, use the three corresponding noisy sums in the sample
# covariance formula. The same noisy reading total serves all three cells
# in the reading row. No further access to the scores is needed.
#
# $$s_{xy} = \frac{\sum_i x_i y_i - (\sum_i x_i)(\sum_i y_i)/n}{n-1}.$$


# +
def covariance(x, y):
    return (sums[f"{x}_{y}"] - sums[x] * sums[y] / n) / (n - 1)


table = pl.DataFrame(
    {"entrance": entrance} | {y: [covariance(x, y) for x in entrance] for y in finals}
)
print(table)
# -

# A positive entry means the two scores tend to rise together in this
# estimate. Small entries can change sign with the noise. Cells share
# noisy totals, so their errors need not be independent.
#
# The seed fixes only the fictional scores. Releasing another estimate
# on the same cohort costs additional privacy budget.
