# Statistical quantities

The files in S2 Data retain the estimator names used in the analyses.

| File and field | Quantity |
| --- | --- |
| common_period_comparisons.tsv, fields beginning with posterior_ | Summaries of sampled coefficient contrasts. The lower and upper limits are the 2.5th and 97.5th percentiles. |
| common_period_allocation_fits.tsv, mode, lower, upper | Conditional mode and local 95% interval from inverse curvature for one date and position allocation. |
| common_period_allocation_summary.tsv | Summaries across the retained allocations. Quantiles across allocations are distinct from posterior credible intervals. |
| paired_date_and_source_pool_fits.csv | Conditional mode and inverse-Hessian standard error for each paired date allocation and recording pool. |
| source_checked_demonstrations.json, Temporal comparison[].all_units.mean | Posterior mean; lower and upper are equal-tail 95% credible limits. |
| source_checked_demonstrations.json, Temporal comparison[].shared_coverage.mean | Conditional mode; lower and upper form the local inverse-Hessian 95% interval. |
| source_checked_demonstrations.json, Regional comparison[].estimate.mean | Conditional mode; lower and upper form the local inverse-Hessian 95% interval. |

In the shared-coverage and regional summaries, the mean key denotes a conditional mode. Ranges across resampled blocks, geographic weights or date allocations describe variation among those calculations.


## Additional branch comparisons

`late_neolithic_branch_contrasts.tsv` contains all seven comparisons with Z284 in each of four retained common-period fits. `medieval_lineage_contrasts.tsv` contains U106 relative to every other category in the four selected medieval fits. Each coefficient difference is calculated within the same posterior draw. The positive and negative category fields define its orientation. Estimates are changes in log odds per reference standard deviation of the named score. The tables give posterior means, equal-tail 95% credible limits, directional fractions and contrast-specific sampling diagnostics.

`endpoint_near_zero` marks a credible-interval endpoint whose distance from zero is no greater than twice its quantile Monte Carlo standard error. These conditional summaries do not adjust for exploratory selection. These branch comparisons do not inherit overlap, omission or prediction checks conducted only for I1–Z284 or U106–Z284.

`earlier_migration_posterior_contrasts.tsv` retains the ten original posthole–hearth posterior comparisons. These differ from the conditional modes and paired date-allocation summaries. `falkoping_specimen_links.tsv` links published genomic assignments, radiocarbon laboratory identifiers and strontium measurements; its original and alternative date fields retain distinct source assertions. Broad I1 does not establish close kinship, and strontium does not directly identify birthplace.

`exploratory_search_summary.tsv` identifies the three tied minimum guard p-values and the two stored representations of the nominated medieval contrast. The guard is the larger of the phylogenetic and spatial p-values. Stored ranks distinguish retained rows within ties, not independent tests or degrees of selection bias. All 9,984 Holm-adjusted values were one. The complete retained search and its recalculation are part of the library deposit.


## Numerical fit diagnostics

`medieval_weighted_fit_diagnostics.tsv` reports finite-value, maximum-gradient and minimum-curvature checks for all 2,394 retained focused crossed-weight fits. Accepted fits have finite evaluations, maximum absolute gradient below 0.00001 and strictly positive local curvature. These checks establish a local conditional mode, not global uniqueness.

`definition_versions.tsv` identifies the archived source definitions and supplied software definitions and the checks of numerical or executable content. The original files are preserved with the controlled verification materials.
