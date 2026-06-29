# Data Format

The public code expects the following logical inputs.

## 1. Clinical Table

Recommended columns:

- `patient_id`
- clinical covariates such as age, PSA, Gleason score, and stage

## 2. Morphology Table

Recommended columns:

- `patient_id`
- one column per morphology feature

## 3. Survival Table

Required columns:

- `patient_id`
- `time`
- `event`

Where:

- `time` is the follow-up duration
- `event` is the event indicator

## 4. Patch Feature Array

Expected shape:

```text
[N, num_patches, feature_dim]
```

Example:

```text
[5, variable patches, 2048]
```

## Privacy Note

Do not publish raw WSIs, patient identifiers, original hospital paths, or patient-level derived features from the real cohort.
