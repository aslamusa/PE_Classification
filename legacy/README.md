# legacy/

`original_masking_colab.ipynb` holds the unchanged notebook cells that produced the lung-masked CT volumes of the paper (lung segmentation, convex hull, masking). See the first cell of the notebook for the run order and the output folders.

It is kept for provenance. For re-running, use `scripts/01_lung_masking.py`, which performs the same three steps (same `lungmask` call on the `(Z, H, W)` int16 volume, same slice-wise `skimage` convex hull, same -1024 HU fill) in one stage with local paths.

Not included: the code that converted the RSNA DICOM series to `volume.nii.gz` (the input of this notebook). It could not be found in the project files.
