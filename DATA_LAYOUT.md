# Repository data layout

- `Data/Bipolar/`: original local study recordings, already tracked in this repository.
- `Data/NinaPro/DB2/`: all 40 official DB2 ZIP archives, source snapshot and download manifest.
- `Data/ExternalTest/`: complete copy of the workspace test directory, including Data.zip, original extensions and participant reference image.
- `artifacts/`: analysis outputs, feature tables, model results and verification outputs.
- `docs/assets/workspace/`: project images originally stored outside the repository.

Large ZIP archives and the large primary feature table use Git LFS. Install Git LFS and run `git lfs pull` after cloning to retrieve the actual data. This includes approximately 18.26 GB of DB2 archives.

From the repository root, run:

    python artifacts/analysis/ninapro_db2_comparison/analyze.py
    python artifacts/analysis/ninapro_db2_comparison/analyze_test.py

Analysis requires the project dependencies plus pandas. Original external workspace copies are retained. Local virtual environments, Python caches, partial downloads and temporary PDF-rendering caches are not source assets.

The external test data are preserved verbatim, including duplicate files and unusual `.hdM5` extensions; preservation is not a claim that all files have passed analysis validation. See the comparison report for the scoped `.hdf5` audit.
