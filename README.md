# Data Quality Assessment and Improvement Pipeline

A structured pipeline to assess, improve and validate the quality of a real-world dataset, and to
measure how those improvements affect downstream machine learning performance.

Course project — *Data and Information Quality*, MSc Computer Science
& Engineering, Politecnico di Milano.

**Authors:** Giovanni Setaro · Sofia Terracciano · Ilaria Tosti

📄 Full write-up: [`DIQ_report.pdf`](DIQ_report.pdf)

---

## 1. Project overview

The objective is to transform raw data into a clean, consistent and reliable dataset, and to
demonstrate that higher data quality translates into better analytical and predictive
performance. The pipeline runs end to end: quality assessment, profiling, transformation,
missing-value handling, outlier detection, deduplication, and a final evaluation that compares a
classifier trained on the raw data against one trained on the cleaned data.

### The dataset

**Food service establishments in the City of Milan** — bars, restaurants, pizzerias, ice cream
parlours and similar — comprising **2,070 records across 12 attributes**: business type, sign
name, address (street type, name, number, street code), municipal district, commerce and sales
format, and counter surface area.

It is a genuinely dirty dataset, which is what makes it useful:

- **78.75 % completeness** — `Insegna` missing in 71 % of records, `Forma commercio` in 49 %
- **22 exact duplicate rows**, plus near-duplicates differing only in address formatting
- **UTF-16 encoding** whose byte-order mark corrupts the first column header
- **Inconsistent categories** — the same activity appears as `GIOCO VIDEO` and `GIORO VIDEO`,
  while `BAR CAFFÈ` is stored as `BAR CAFFYY` from a mangled accent
- **Mixed-content fields** — `Ubicazione` packs street type, name and number into a single
  string; `Settore storico pe` packs primary and secondary activities into a semicolon-separated
  list

## 2. Setup choices

**Libraries.** `pandas` and `numpy` for data manipulation; `scikit-learn` for machine learning
(Random Forest, model selection, metrics); `seaborn` and `matplotlib` for visualization;
`ydata-profiling` for automated profiling; `recordlinkage` for entity resolution; `mlxtend` and
`efficient-apriori` for association rules.

**Missing value standardization.** The raw file encodes absent values inconsistently — three
dots, `nan`, `NaN`, `None`. All variants are normalized to a single `NaN` representation at load
time, so that every downstream completeness measure counts the same thing.

## 3. Quality assessment and data discovery

A custom `describe_ds()` helper inspects the dataset at every stage of the pipeline, reporting
data types, shape, and null counts per column. It is called repeatedly so that the effect of each
transformation is measurable rather than assumed.

Initial assessment found **22 duplicated rows out of 2,070 records** and an overall
**completeness of 78.75 %**, computed as the ratio of non-null to total values. Uniqueness,
distinctness and constancy were evaluated column by column. The duplicate dimension is
deliberately excluded from the per-column figures, since it carries no meaning at single-column
level.

<img src="images/dq-heatmap-before.png" width="700" alt="Data quality heatmap before cleaning">

## 4. Data profiling

Attributes were partitioned into numerical and categorical. A correlation matrix over the
numerical attributes revealed no strong relationships, so no features were dropped on that basis.

An automated HTML profile report was generated with `ydata-profiling` and exported to JSON, so
that profiling results could be consumed programmatically rather than read by eye.

## 5. Functional dependencies and association rules

The Apriori algorithm was applied in an attempt to surface frequent patterns and functional
dependencies that might guide imputation. The resulting rules proved neither meaningful nor
actionable, and the approach was abandoned. It is documented here because the negative result is
what motivated the attribute-specific imputation strategy adopted in section 7.

## 6. Data transformation and standardization

**Attribute cleaning.** `Civico` contained alphanumeric values such as `38 A`; only the numeric
component was retained and the column converted from `object` to `float`. Several columns were
renamed for clarity — `ZD` to `Municipio`, `Settore storico pe` to `Tipologia attività`, `Via` to
`Nome via`, `Forma commercio` to `Forma commercio effettiva`, `Forma commercio prev` to
`Forma commercio prevista`.

`Tipologia attività` held a semicolon-separated list and was split into `Tipologia primaria` and
`Tipologie secondarie`. The latter exceeded 60 % missing values and lacked any schema
standardization, so it was removed.

**Semantic integration of `Ubicazione`.** A strong semantic overlap exists between `Ubicazione`
and the structured address attributes `Tipo via`, `Nome via`, `Codice via`, `Civico` and
`Municipio`. Street type, name and civic number were parsed out of the free-text field and
compared against the structured columns to compute a **coherence score**. Where coherence was
high and the structured column was null, the extracted value was used to fill the gap.
Intermediate columns created during extraction were then dropped. A manual pass standardized
typographical inconsistencies, converting full street types to their acronyms — `Piazza` to
`PZA`, `Largo` to `LGO`.

**Categorical standardization.** `Tipologia primaria` was collapsed into 13 macro-categories —
`MENSA`, `BAR-CAFFETTERIA`, `GENERE-MERCEOLOGICO`, `TAVOLA FREDDA`, `GASTRONOMIA`, `SALA GIOCHI`,
`RISTORANTE`, `TAVOLA CALDA`, `PUB E BEVANDE`, `DISCOTECA`, `AUTOMATICI`, `PASTICCERIA`, `ALTRO` —
reducing label noise and improving interpretability for the modelling stage.

## 7. Handling missing values

Each attribute received a strategy matched to its semantics and to how much of it was missing:

| Attribute | Strategy | Rationale |
|---|---|---|
| `Civico` | `-1` sentinel | A numeric identifier with no meaningful distribution — statistical imputation would be misleading |
| `Insegna` | Column dropped | 71 % missing; any imputation would have been mostly noise |
| `Tipo via`, `Municipio`, `Codice via` | Rows dropped | Very few nulls, so reliability is preserved at negligible cost in dataset size |
| `Superficie somministrazione` | Mean | Commercial spaces in the same urban context have comparable surface areas |
| `Tipologia primaria` | Mode | Categorical with a dominant class and only 9 % missing |
| `Forma commercio effettiva`, `Forma commercio prevista`, `Forma vendita` | KNN classifier | ~50 % missing with strong dependencies on other attributes — a model-based approach captures relationships that mean or mode cannot |

## 8. Outlier detection

Box plots on the numerical attributes identified implausible values: civic numbers above 10,000
and surface areas above 1,500 m². **Nine records** were removed on that basis — a negligible
fraction of 2,000-plus rows, with a measurable gain in reliability.

Among categorical attributes, the value `RIP` in `Tipo via` occurred exactly once and was removed;
other infrequent categories survived manual semantic verification.

Isolation Forest was additionally applied to `Forma commercio effettiva` and
`Forma commercio prevista`. It flagged a small number of candidates, but manual inspection showed
these were legitimate real-world cases rather than errors, so **no records were removed** on its
basis. The method is reported as executed, not as effective.

## 9. Deduplication and record linkage

Aggregation and imputation introduced additional exact duplicates, which were identified and
removed. A record linkage phase then targeted records that are semantically the same entity
without being byte-identical.

Sorted neighbourhood indexing reduced the comparison space, blocking on a composite address key
built from `Tipo via`, `Nome via` and `Civico`. Similarity measures were chosen per attribute
type:

- **Jaro–Winkler** on the address key — effective on short strings and robust to the
  typographical variation common in street names
- **Exact match** on `Forma commercio effettiva`, `Forma commercio prevista`, `Forma vendita` and
  `Tipologia primaria`, already standardized in the previous stage
- **Gaussian similarity** on `Superficie somministrazione`, where small numeric differences should
  not block a match

An aggregate score with a threshold of **5.6 out of 6** identified **26 matching pairs**, one
record of each being removed.

## 10. Final data quality assessment

| | Before | After |
|---|---|---|
| Completeness | 78.75 % | **100 %** |
| Duplicate rows | 22 | **0** |
| Records | 2,070 | 1,987 |

<img src="images/dq-heatmap-after.png" width="700" alt="Data quality heatmap after cleaning">

## 11. Data analysis and machine learning

A Random Forest classifier (300 trees) was trained to predict `Forma vendita` from
`Tipologia primaria`, `Superficie somministrazione`, `Municipio`, `Codice via` and `Tipo via`.
Categorical attributes were encoded and the data split into training and test sets.

The identical experiment was repeated on the uncleaned dataset, where missing values were filled
with zero for numerical attributes and with the label `Unknown` for categorical ones — the minimum
required to make the raw data trainable at all.

## 12. Results

| Metric (weighted) | Raw data | Cleaned data |
|---|---|---|
| Accuracy | 61.59 % | **74.12 %** |
| Precision | 60.09 % | **71.16 %** |
| Recall | 61.59 % | **74.12 %** |
| F1-score | 59.54 % | **72.32 %** |

<img src="images/accuracy-comparison.png" width="520" alt="Accuracy: cleaned vs uncleaned">

<img src="images/confusion-matrices.png" width="820" alt="Confusion matrices, cleaned vs uncleaned">

The confusion matrices show where the gap originates. On raw data the model spends much of its
capacity on an `Unknown` class that is not a real category at all — it is simply what missing
values become once encoded. Cleaning removes that phantom class, and the four genuine categories
separate more sharply.

One caveat is worth stating explicitly: the two models are not trained on identical label sets,
precisely because the raw data carries that extra class. The comparison therefore measures the
end-to-end effect of the pipeline rather than a controlled ablation of any single cleaning step.

> **Note on reproducibility.** The figures above come from re-running the notebook with current
> library versions and differ by roughly a percentage point from those in `DIQ_report.pdf`
> (72.61 % accuracy, 70.59 % F1 on cleaned data). The direction and magnitude of the effect are
> unchanged; the drift is attributable to `scikit-learn` and `pandas` version differences.

## 13. Conclusions

Systematic data quality management is not a preliminary chore but a determinant of downstream
results. Cleaning, standardization, semantic integration and deduplication turned a dataset that
was 78.75 % complete and carried 22 duplicates into a fully complete, duplicate-free resource —
and the classifier trained on it gained roughly 12 accuracy points over the same model trained on
the raw data.

---

## Repository structure

```
diq.ipynb            # the full pipeline, with all outputs
DIQ_report.pdf       # written report
requirements.txt
data/
├── data.csv            # raw dataset (UTF-16), as published
└── clean_dataset.csv   # cleaned output produced by the notebook
images/                 # figures used in this README
```

## Running it

```bash
pip install -r requirements.txt
jupyter notebook diq.ipynb
```

Paths are relative to the repository root, so the notebook runs as-is after cloning. Total
runtime is well under a minute. The profiling step writes `CAFFE_REPORT.html` and
`CAFFE_REPORT.json` to the working directory; both are gitignored.
