To verify the published odds ratios from the archived coefficients and shared widths with Python 3.12, run:

python -B reproduce_shared_range_effects.py --check-public

This public check verifies the aggregate inputs, cell counts and exponentiated estimates and intervals. Recomputing the widths from individual locality scores requires the controlled measurements.

The shared-range calculation uses the archived direct-score coefficients and specified measured cohorts.
The JSON records the median shared widths and the transformed odds ratios and approximate intervals.

With access to the controlled measurements, extract S1_Code.zip to CODE and place the four retained measurement files in MEASUREMENTS.
Run from the extracted S3 Data folder with Python and the pinned dependencies in S1 Code.

python -B reproduce_shared_range_effects.py --code CODE --measurements MEASUREMENTS --output Shared_ranges_check.json
