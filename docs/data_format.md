# Input contract

Four CSV tables must have exactly the same unique, nonempty `patient_id` values.
Tables may be ordered differently: the loader joins by ID. IDs are read as strings.

| File | Required contents |
| --- | --- |
| clinical.csv | patient_id and explicitly configured numeric clinical columns |
| morphology.csv | patient_id and explicitly configured numeric morphology columns |
| survival.csv | patient_id, time (finite and positive), event (1=event, 0=censored) |
| patch_manifest.csv | patient_id, path (one numeric .npy bag per patient) |

Bag shape is [number of patches, feature dimension]. Bags must be nonempty,
finite and share the same feature dimension. Paths are relative to the manifest.
No pickled arrays are loaded. Clinical and morphology CSVs may contain NaN;
training medians impute these before training-derived population z-score scaling.
Entirely missing training columns and infinite feature values are invalid.
This portable loader's support for missing values does not establish that
imputation occurred in the manuscript cohort.

Config paths are relative to config.json. `clinical_columns` and
`morphology_columns` set the exact predictor order. Encode categories before use
and document that encoding. Do not include identifiers, follow-up or outcomes as
predictors. `group_dims` must sum to the morphology column count and describe
consecutive semantic groups. The five synthetic groups are arbitrary; replace
them with your scientifically defined feature groups. Time units must be uniform.
