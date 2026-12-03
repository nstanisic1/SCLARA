# SCLARA analysis and figures

The article uses archaeological evidence and recorded ancestral localities to compare the landscapes represented by paternal lineages. The code implements the seven-family comparisons, the posthole–hearth inventory comparison and the matched medieval comparison described in the article. The accompanying tables identify the provenance and scope of the results.

The manuscript and supplementary appendix are distributed separately. `CITATION.cff` identifies the software, and `DATA_ACCESS.md` gives the library contact and source-specific conditions for controlled verification materials.

## Reproduce the public outputs

Use Python 3.12 with the environment described in requirements.txt and an installed Arial font for the journal figures. From this directory, run the following command.

~~~text
python -B reproduce.py --output reproduced
~~~

For a local check on a system without Arial, add `--figure-font "Liberation Sans"` if that font is installed. The submitted artwork uses Arial. Changing the font affects the appearance of the figures only.

The command checks the manifest, runs the numerical consistency tests supplied with the release, evaluates the worked example and reproduces the article figures from the accompanying aggregate evidence. The worked example uses simulated records and exercises the chronology, spatial measurement and unit-level likelihood. The figure checks reproduce numerical displays from retained scientific outputs. They include all five main figures and both supplementary figures. The supplementary figures use the complete common-period posterior table and the fixed chronology simulation summaries. Empirical refitting uses the protected numerical inputs available through Singidunum University Library. Checking the original genealogy records and their reconciliation additionally requires access to the dated sources under their providers' terms.

The public test suite includes the positional-stream, source-identity, ancient-source metadata and restricted-cohort consistency checks. These tests use synthetic fixtures and run with the ordinary reproduction command.

The compiled Stan likelihood can also be checked against fixed Python density and gradient values for single-origin, multiple-origin and mixed-origin units. With the R environment in `renv.lock` installed, run from the software root:

~~~text
Rscript tests/check_stan_contract.R
~~~

This optional check requires the R packages and C++ toolchain used for posterior sampling. It writes its result to `build/stan_contract_check.json` and does not use empirical data.

## Refit from the protected numerical dataset

Request the study's numerical verification dataset from **biblioteka@singidunum.ac.rs** and follow its README and input guide. The dataset supplies calculated measurements, coded locality bundles and dependence groups, fixed model designs, coefficient draws, held-out probabilities and simulation inputs. It covers the retained empirical comparisons and simulation experiments. Its verification script checks file identities, the likelihood and retained estimates against this software; optional refitting and Stan export use the same model definitions.

The numerical dataset excludes original website exports, names, kit numbers, ancestral-place text and raw paternal coordinates. The calculated measurements remain geographically informative and require controlled handling. Refitting from those measurements does not independently reconstruct the genealogy reconciliation or validate ancestral-place claims. Original-source verification remains a separate task under the providers' conditions.

## Re-estimate the medieval comparison

The threshold, controls, lineage contrast and archaeological feature rules are given in analysis/Medieval_validation_specification.json. The retained input set contains analysis/specification.json and the archived later_0km.npz, later_cohort.npz, common_cohort.npz and later_support.json produced by the original Swedish measurement code. Their hashes are listed in the measurement verification and model summary. The source catalogue at the package root identifies the third-party inputs. Each source's access and reuse terms apply.

Researchers with authorized access to the source root and retained measurements can run the following command.

~~~text
python -B reproduce.py --output empirical --restricted-source-root SOURCE_ROOT --retained-measurements MEASUREMENT_DIRECTORY
~~~

This rebuilds the matched data and compares the four conditional fits and held-out predictions on both grids. The optional --crossed-dependence argument of analysis/fit_medieval_comparison.py estimates the geographic and paternal reweighting distributions. The optional --posterior-design argument writes the designs for posterior sampling and the Stan model to an unused controlled-access directory. Use the supplied sample.R and the environment in renv.lock to fit those designs. Files produced with these options that include design rows or individual-linked measurements require the same protection as their input data.

The archaeological site shares can be checked with analysis/audit_medieval_support.py, which accepts the same source root and retained measurement directory. This check also requires the original archaeological archive and position stream registry, retained source pool, and authorized Swedish paternal-origin inputs. It reproduces the contribution of each public archaeological site and publishes no ancestral locations.

The map in Fig 2 uses all eligible positions for the four target features, the modern Natural Earth outline, and cell-level cohort support on the original 200 km grid. Both grid designs remain in the numerical comparison. Its compact numerical source is `results/article/Medieval_geographic_support.json`. The corresponding export script reconstructs the display from the same authorized source and measurement inputs. The output omits per-cell lineage counts and any paternal coordinate.

If a custodian provides the two exact reduced medieval design files and the matching verification receipt, researchers can verify the conditional estimates and held-out predictions independently of the source preparation. The optional crossed output also reruns the 399 fixed reweightings for each model and grid using the fixed group assignments.

~~~text
python -B -m analysis.prepare_controlled_comparison --source-root . --reference results/article/Medieval_comparison_modes.json --verify CONTROLLED_DESIGNS
python -B -m analysis.prepare_controlled_comparison --source-root . --reference results/article/Medieval_comparison_modes.json --verify CONTROLLED_DESIGNS --crossed-output REDUCED_CROSSED_REPLAY.json
~~~

The replay includes attempted and retained fits, failure indices, finite-value checks, maximum absolute gradients, minimum curvature, the number of positive modes and the three reported quantiles. Compare them with the corresponding summaries in results/article/Medieval_crossed_dependence.json. This route starts from the retained model inputs. Auditing genealogy reconciliation, site eligibility, exposure construction and the original group assignments requires the original sources. The reduced designs carry source-specific access and privacy conditions even though they omit direct identifiers.

## Verify the retained Swedish demonstrations

With controlled access to the retained study archive and its numerical result collection, run this command from the extracted code package.

~~~text
python -B -m analysis.verify_retained_demonstrations --archive ARCHIVE_ROOT --collection COLLECTION_BUILD --output archive_verification.json
~~~

The command verifies the original and extended posterior and conditional result records, including the four focused medieval posterior jobs. The complete collection contains 34 posterior jobs: 22 original jobs with 96,000 retained rows, eight extension jobs with 32,000 rows, and four focused medieval jobs with 16,000 rows. It reconstructs the Mannaberg score at a public heritage register representative point, the regional and shared-coverage checks, the earlier and expanded source-pool comparison, all 840 common-period rows, and the 15,480 paired conditional contrasts. It also checks the retained evaluation records and summaries. Full refits follow the canonical archive instructions and require the original input snapshots. The Mannaberg example itself requires only the dated archaeological archive, database, adjudications, specification and public coordinate inventory. Run `python -B -m analysis.public_mannaberg --help` for the reconstruction arguments.

To collect all 34 diagnosed posterior jobs into a new result directory, supply the focused posterior directory explicitly. The command verifies the design freezes and sampling receipts, preserves failed-attempt diagnostics, and stores every retained coefficient as an unchanged float64 value.

~~~text
python -B -m analysis.collect --build COLLECTION_BUILD --focused-posterior COLLECTION_BUILD/focused_medieval --output NEW_RESULTS_DIRECTORY
~~~

The focused directory contains its own `designs.json`, `design_freeze.json`, `mixture.stan`, `specification.json`, `sample.R` and sampled results. Without `--focused-posterior`, the collection contains 30 posterior analyses. The verification archive includes all four focused medieval analyses.

## Reproduce the historical simulation benchmarks

The controlled archive retains the historical simulation inputs separately from the corrected empirical inputs. These experiments retain their original designs, seeds and outcome-informed conditions. From the software directory, run:

~~~text
python -B -m analysis.benchmarks --inputs ARCHIVE_ROOT/data/benchmarks --data ARCHIVE_ROOT/data --specification ARCHIVE_ROOT/analysis/specification.json --measurements ARCHIVE_ROOT/measurements --chronology ARCHIVE_ROOT/data/benchmarks/chronology --output NEW_BENCHMARK_RESULTS --workers 1
~~~

The command computes the declared finite batches and records every attempted fit. A partial run made with `--limit` is identified as incomplete; interpretive summaries require all declared fits to pass. These benchmarks evaluate estimation, temporal attribution and prediction under their fixed designs. They do not independently validate the archaeological interpretations or discovery-stage selection.

## Evidence files

- results/article contains the Mannaberg family contributions, paired date and source-pool summaries, comparisons under shared archaeological coverage, and the matched medieval results.
- results/supporting_data contains the archaeological location table and the complete retained common-period estimates.
- The common-period allocation tables retain all 384 conditional estimates from 64 paired date and position allocations on each linear grid. Their six summaries underlie Table S24. These are conditional modes and inverse-Hessian normal intervals.
- results/supporting_data/Source_Attribution.md identifies the providers, changes and reuse conditions for the geographic inventory and figure.
- SOURCES.tsv gives the original file-level citations, source roles, identifying checksums and reuse conditions.

The software is distributed under the MIT licence provided in LICENSE. Source-provider licences and restrictions continue to apply to the data and research materials.

## Reproduce the medieval site and geography sensitivity

With authorized access to the same empirical source root and exact retained measurements, run:

~~~text
python -B -m analysis.independent_validation.medieval_sensitivity --source SOURCE_ROOT --measurements MEASUREMENT_DIRECTORY --reference results/article/Medieval_comparison_modes.json --support results/article/Medieval_archaeological_support.json --output medieval_sensitivity.json
~~~

The command checks the original target proximities and model estimates before fitting and validates the changed scores against the archived projection routine. The aggregate reference output is available in results/article/Medieval_sensitivity_verified.json. The sensitivity neither changes the retained unit samples nor requires exporting any individual-level records.

## Verify the within-cell score ranges

S3 Data and results/article/Medieval_score_overlap.json give the total eligible locality cells for each design and the number with shared scores. A second count gives the cells where the shared range spans at least one reference standard deviation. Each paternal unit contributes one mean score in each cell containing one or more of its reported places. A cell needs at least two distinct paternal blocks from each lineage. This rule uses the location of each reported place. The criterion for retaining a whole unit in the fit uses the mean location of its places. A unit with places in more than one cell can contribute to multiple cell counts.

The summary gives the intersection of the full observed ranges and the intersection of the middle 80% ranges. The latter uses the 10th and 90th percentiles of the unit scores for each lineage. The counts are pooled across cells by grid design. The export includes no cell positions, individual scores or block identifiers.

With access to the exact retained measurement files under the applicable source conditions, reproduce the published counts as follows.

~~~text
python -B -m analysis.audit_medieval_score_overlap --source-root SOURCE_ROOT --measurements MEASUREMENT_DIRECTORY --output score_overlap.json
~~~

The script checks the input hashes and pooled score ranges from the retained estimates before comparing its output with the packaged counts. The controlled mode of reproduce.py runs the same check. This calculation uses the specified cohorts and retained scores.


## Reproduce the additional branch tables

With the protected numerical dataset and the R dependencies declared in `renv.lock`, run:

~~~text
python -B -m analysis.export_additional_contrasts --dataset Numerical_inputs.zip --output branch_tables
~~~

An extracted dataset directory can be supplied instead of the ZIP. Add `--rscript PATH_TO_RSCRIPT` when Rscript is not on the executable path. The command reconstructs the complete branch comparisons and quantile diagnostics from the retained draws, verifies a previously reported contrast in each fitted model, and exports the ten earlier Migration-period posterior summaries. It neither refits a model nor reads original genealogy records. The three numerical exports can be compared with the corresponding files in `results/supporting_data`; the published Falköping specimen table records its source locators separately.

The source definitions supplied with this software version identify the reproduction inputs for this software version. The controlled archive also preserves the original definitions and implementation files. Historical input identities remain distinct from the exact hashes of the supplied software definitions.
