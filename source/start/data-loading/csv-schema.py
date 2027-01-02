# # Load a CSV with a public schema
#
# A district wants to publish the total time its residents spent using
# a service. The district code is `007`. With the sample CSV below, Polars
# infers an integer column and reads `007` as `7`. How can we keep the
# leading zeros without inspecting any confidential rows?
#
# Use the public file specification to set the column types before reading
# the file. Here the district code is a string, even when every code in the
# file consists of digits.
#
# Each row in this fictional export belongs to a different person. In
# practice, verify that the collection process guarantees this. If one person
# can contribute several records, use an appropriate contribution bound
# or an [identifier-based privacy unit](https://docs.opendp.org/en/v0.16.0/getting-started/tabular-data/identifier-truncation.html).
#
# ## Declare and project the columns
#
# Suppose the next export puts the staff note before the minutes. A full
# `schema` assigns types by position. If a note happens to be a number,
# we could sum it as minutes without seeing a parsing error.
#
# Use `schema_overrides` to match types by column name. Turn off type
# inference and check that the file has exactly the expected columns.
# Only the district code and minutes go to OpenDP. The note stays in the CSV.

# +
from pathlib import Path
from tempfile import TemporaryDirectory

import opendp.prelude as dp
import polars as pl

dp.enable_features("contrib")

csv_schema = {
    "district_code": pl.String,
    "minutes": pl.Int64,
    "staff_note": pl.String,
}
fictional_csv = (
    "district_code,staff_note,minutes\n007,example,15\n042,demo,5\n007,fixture,20\n"
)
# -

# ## Release a noisy sum for district 007
#
# Choose the district and the range of 0 to 60 minutes per person in
# advance. The export process guarantees at most 100 rows per file.
# `max_length=100` tells OpenDP about that guarantee. It does not truncate
# a longer file.
#
# Keep the file available until the lazy query finishes. OpenDP clips
# each contribution to the chosen range and adds noise to the sum.
# The reported total can be negative, especially for a small district.

# +
with TemporaryDirectory() as folder:
    csv_path = Path(folder) / "visits.csv"
    csv_path.write_text(fictional_csv, encoding="utf-8")

    rows = pl.scan_csv(csv_path, schema_overrides=csv_schema, infer_schema=False)
    if set(rows.collect_schema().names()) != set(csv_schema):
        raise ValueError("Expected the columns in the public file specification.")

    visits = rows.select("district_code", "minutes")
    context = dp.Context.compositor(
        data=visits,
        privacy_unit=dp.unit_of(contributions=1),
        privacy_loss=dp.loss_of(epsilon=1.0),
        split_evenly_over=1,
        margins=[dp.polars.Margin(max_length=100)],
    )
    query = (
        context.query()
        .filter(pl.col("district_code") == "007")
        .select(pl.col("minutes").dp.sum((0, 60)).alias("noisy_minutes"))
    )
    result = query.release().collect()

print(result)
# -

# A fixed schema helps keep the analysis aligned with the data contract.
# It does not by itself make parsing or error messages private. Handle
# unexpected headers and values inside the trusted data-loading process,
# and avoid publishing row-level exceptions, examples from the file, or
# exact intermediate totals.
