# NinaPro DB2

Source: https://ninapro.hevs.ch/instructions/DB2.html
Downloaded from the official DB2_Preproc links listed on that page.

40 subjects; 49 movements plus rest; 12 EMG channels sampled at 2 kHz.
Archives contain MATLAB data, including EMG, accelerometer data and labels.
The website contains conflicting repetition descriptions (10 and 6); check the actual repetition/rerepetition arrays for analysis.

## Files
- DB2_s1.zip ... DB2_s40.zip: original official archives, retained without extraction.
- *.part: incomplete downloads; not usable as complete ZIP archives.
- manifest.json: packages that have passed ZIP CRC verification, with source URLs and member sizes.
- source.html: snapshot of the official instructions page.
- download.py: resumable ranged downloader and ZIP CRC validator.

## Resume or verify
From the project directory:

    python data/NinaPro/DB2/download.py

The script downloads missing bytes and validates every completed archive. Completion is indicated by COMPLETE 40 packages and verified_packages=40 in manifest.json.

Please cite the dataset publication when using the data:
Atzori et al., Electromyography data for non-invasive naturally-controlled robotic hand prostheses, Scientific Data (2014).
https://doi.org/10.1038/sdata.2014.53
