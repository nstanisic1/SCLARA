# Data access and attribution

The software version supplied in this release is archived at [Zenodo DOI 10.5281/zenodo.24787941](https://doi.org/10.5281/zenodo.24787941). `CITATION.cff` gives its citation.

The MIT licence applies to the software and software documentation. Third-party data retain their original terms. Aggregate numerical results produced for this study may be reused with attribution to Nemanja Stanisic and SCLARA. Cite the original data providers when reusing their evidence. Geographic sources and figure attributions are identified in `results/supporting_data/Source_Attribution.md`.

The public package contains code, model specifications, a synthetic example, numerical tests, aggregate estimates and diagnostics, the source catalogue, public archaeological and ancient-sample coordinates, and the files needed to reproduce the reported numerical displays. The manuscript and supplementary appendix are supplied separately. Third-party paternal-source snapshots, reconciled participant-linked records, paternal-origin coordinates and individual model designs are excluded from the public package.

`SOURCES.tsv` records source citations, roles, versions or access dates, URLs, locators and access conditions. Checksums identify retained digital files; a bibliographic reference can instead be identified by its publication and section or page. The archaeological coordinate inventory contains site and geometry representatives and published ancient find locations. It excludes the 1,404 participant-linked paternal-origin positions. A site representative does not establish the position of an individual grave or an ancestor’s residence.

The [statistical data dictionary](results/supporting_data/Statistical_quantities.md) distinguishes posterior summaries, conditional estimates and ranges across date allocations.

## Requests for controlled analytical materials

Address requests to **Singidunum University Library, biblioteka@singidunum.ac.rs**. Identify SCLARA Sweden and the analyses to be verified. The protected numerical dataset contains the calculated archaeological measurements, coded paternal-unit and locality bundles, coded dependence groups, fixed model designs, retained coefficient draws, held-out probabilities and simulation inputs needed to refit the reported comparisons. Its README, data dictionary and input guide explain the available materials and reproduction commands.

The dataset omits original website exports, names, kit numbers, ancestral-place text and raw paternal coordinates. Numerical measurements and grouping information may nevertheless permit geographical or source linkage. Access is therefore for research verification under conditions that prohibit identification of participants or families and unauthorised onward disclosure. The library supplies the conditions with the files. The public summaries alone do not support empirical refitting.

For Visual DNA-derived material, copy **Jari Kinnunen, info@visual-dna.net**, on the verification request before undertaking independent verification, as he requested. His permission covers use of the 3 November 2026 study snapshot; prior contact distinguishes it from the frequently updated live database. Leif Boström permitted research use of his southern Norrbotten compilation and communication of the research results. FamilyTreeDNA-derived material remains subject to [FamilyTreeDNA's terms](https://www.familytreedna.com/legal/terms-of-service). These permissions are not a licence to redistribute original third-party snapshots.

The numerical dataset supports refitting from the retained measurements. Checking the original genealogy records, their reconciliation and the assignment of ancestral places additionally requires the dated source records. Request original exports from the providers under their applicable terms. Compare authorised source files with the checksums in SOURCES.tsv; a current download may differ from the study input. The library dataset does not confer access to a provider's original records or permission for their redistribution.

## Reproduction

`python -B reproduce.py --output reproduced` runs the tests and synthetic example and regenerates the five main and two supplementary figures from aggregate evidence. This public workflow verifies the displays without access to participant-linked inputs. The controlled workflows in `README.md` check measurements, refit comparisons and verify retained results when the exact authorised inputs are available.
