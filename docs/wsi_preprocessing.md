# Automated WSI preprocessing

Implementation: `feature_extraction/extract_wsi_patches.py`, based on the original
study extraction script. Input/output paths are explicit CLI arguments. The
authors confirmed that no additional manual region selection or removal was
performed during patch preprocessing. This statement concerns patch extraction,
not cohort eligibility or diagnostic review.

For each case directory, the script selects the largest .tif/.tiff file by byte
size. It constructs an aspect-ratio-preserving thumbnail of maximum dimension
2048 pixels, converts it to HSV, and applies Otsu thresholding to saturation.
A 5x5 elliptical kernel performs one opening and two closings. Connected components
smaller than 500 thumbnail pixels are discarded using 8-connectivity.

Default extraction is at slide level 0 with 256x256 patches and nominal stride
256. Candidate coordinates are generated on the thumbnail grid and mapped to
slide coordinates with rounding; do not infer a mathematically exact disjoint
256-pixel grid. Candidates require tissue-mask coverage >=0.50 and must remain
within the slide boundaries. For each RGB patch, OpenCV grayscale conversion
is followed by Laplacian variance (CV_64F) and grayscale standard deviation.
Both variance >=80 and standard deviation >=10 are required (8-bit intensity
scale). JPEG output quality is 80. These are automated tissue/texture QC rules,
not specific detectors guaranteed to remove all folds, ink, blur or other artifacts.

```bash
python -m pip install -r requirements-wsi.txt
# Install the native OpenSlide library separately for your operating system.
python -m feature_extraction.extract_wsi_patches --wsi_root /path/to/cases --out_dir /path/to/new_patches --case_id SYN001 --save_debug
```

Default sampling is grid. Optional random sampling caps candidates at 20000 with
seed 42; it is not the default. `--resume` skips a case when JPEGs already exist,
so it does not repair missing manifests. Prefer a fresh output directory for
an auditable extraction. Save the exact command and dependency versions.

`index_parts` CSVs record retained coordinates, tissue coverage, Laplacian
variance, grayscale SD and output paths. They do not record rejected candidates.
The historical audit found retained-patch manifests for 246 of 249 study patients;
all 389140 retained rows were level 0 / 256 pixels and met the stated QC minima.
For the remaining three patients, identical preprocessing is author-confirmed;
retained manifests alone cannot independently verify their extraction history.
No patient identifiers or original slide paths are distributed here.
