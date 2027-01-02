# # Comparing error for a private mean
#
# How much noise should you expect when publishing a mean? This recipe
# compares the effect of the number of records and the privacy budget
# using fictional, bounded scores. It revisits the
# [original utility notebook](https://github.com/opendp/smartnoise-samples/blob/master/analysis/utility_laplace_mean.ipynb)
# using the current OpenDP API.
#
# ## Set up the comparison
#
# In each scenario, the dataset size is public and fixed. Each person
# contributes one score, and scores are known to be in [0, 1]. Two datasets
# are neighbors if one person's score is replaced. OpenDP's symmetric
# distance counts this as two edits: removing one record and adding another.
#
# A single replacement can move the exact mean by at most `1 / size`.
# In ideal arithmetic, Laplace noise with scale `1 / (size * epsilon)`
# gives the requested privacy bound. The code uses OpenDP's calibration
# so the actual measurement's privacy map includes the library's
# numerical stability allowances.
#
# The mean transformation and Laplace measurement are `contrib` features,
# which require explicit opt-in while their review is ongoing.

# +
from math import sqrt
from statistics import fmean

import matplotlib.pyplot as plt
import opendp.prelude as dp

dp.enable_features("contrib")
# -

# ## Plan a single release
#
# Suppose we fix epsilon at 0.5 and want the noise to move the mean by
# at most 0.05 with 95% probability. Can we meet that target?
# Under the continuous Laplace model, the tolerance below is the 95th
# percentile of the absolute error. We can compute it before reading
# any scores or drawing noise. The remaining 5% is `alpha`.

# +
sizes = (16, 64, 256)
epsilons = (0.25, 0.5, 1.0)


def calibrate_mean(size, epsilon):
    input_domain = dp.vector_domain(
        dp.atom_domain(bounds=(0.0, 1.0), nan=False), size=size
    )
    mean = dp.t.make_mean(input_domain, dp.symmetric_distance())

    def private_mean_at_scale(scale):
        return mean >> dp.m.then_laplace(scale=scale)

    scale = dp.binary_search_param(private_mean_at_scale, d_in=2, d_out=epsilon)
    private_mean = private_mean_at_scale(scale)
    assert private_mean.check(2, epsilon)
    return private_mean, scale


confidence = 0.95
target = 0.05
for size in sizes:
    _, scale = calibrate_mean(size, epsilon=0.5)
    tolerance = dp.laplacian_scale_to_accuracy(scale=scale, alpha=1 - confidence)
    print(
        f"{size:3d} scores: tolerance = {tolerance:.4f}, meets target = {tolerance <= target}"
    )
# -

# With 64 scores the tolerance is about 0.094, above our target.
# With 256 scores it falls to about 0.023. The 95% refers to the noise
# in one release of the mean of these scores. It says nothing about how
# well this sample represents a larger population.
#
# ## Simulate the error
#
# Compare each noisy mean to the exact mean of the same fictional scores.
# For continuous Laplace noise with calibrated scale `b`, the theoretical
# root mean squared error (RMSE) is `sqrt(2) * b`. We also estimate RMSE
# from 400 draws per scenario. The estimated values vary between runs.
#
# Publishing every draw or every scenario for the same confidential
# dataset would spend privacy budget repeatedly. Here, the repetitions
# are a simulation on invented scores, and each table row describes a
# separate hypothetical release.

# +
draws = 400
results = []

for size in sizes:
    scores = [(index % 13) / 12 for index in range(size)]
    exact_mean = fmean(scores)
    for epsilon in epsilons:
        private_mean, scale = calibrate_mean(size, epsilon)
        observed_rmse = sqrt(
            fmean((private_mean(scores) - exact_mean) ** 2 for _ in range(draws))
        )
        results.append((size, epsilon, scale, sqrt(2) * scale, observed_rmse))

print(f"{'Size':>4s} {'Epsilon':>7s} {'Scale':>9s} {'Theory':>9s} {'Observed':>9s}")
for size, epsilon, scale, theory, observed in results:
    print(f"{size:4d} {epsilon:7.2f} {scale:9.5f} {theory:9.5f} {observed:9.5f}")
# -

# ## Read the results
#
# Look at the row for 64 scores and epsilon 0.5. The theoretical RMSE
# is about 0.044. Although that is below 0.05, the 95% tolerance above
# shows that this setting misses our target.
#
# At a fixed epsilon, more records reduce the effect of one replacement.
# At a fixed size, a smaller epsilon requires more noise. Lines show the
# continuous Laplace reference using the calibrated scale, and crosses show
# the estimates from the simulated draws.

# +
_, axis = plt.subplots(layout="constrained")
for epsilon in epsilons:
    rows = [row for row in results if row[1] == epsilon]
    line = axis.plot(sizes, [row[3] for row in rows], label=f"Epsilon = {epsilon:g}")[0]
    axis.scatter(sizes, [row[4] for row in rows], color=line.get_color(), marker="x")
axis.set(
    xscale="log",
    yscale="log",
    xlabel="Public dataset size",
    ylabel="RMSE of the released mean",
)
axis.set_xticks(sizes, labels=[str(size) for size in sizes])
axis.set_xticks([], minor=True)
axis.legend()
plt.show()
# -

# These errors describe the added noise around the mean of the bounded
# scores. They do not cover sampling, clipping, or missing-value error.
# Laplace noise is unbounded, so a released mean can fall outside [0, 1].
# Clipping the output to that interval would change the error calculation.
# For a broader discussion, see [Accuracy: Pitfalls and Edge Cases](https://cookbook.opendp.org/dessert/accuracy-pitfalls.html).
