# Dataset inspection

- Official source and naming documentation: https://rose1.ntu.edu.sg/dataset/faceLivenessDetection/
- Discovered MP4 videos: 3137
- Subject folders represented: 18 (2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 18, 20, 21, 22, 23)
- Verified genuine videos: 797
- Verified attack videos: 2340
- Readable under sampled OpenCV decoding: 3137/3137
- Labels use the documented first filename field; `G` is genuine and documented attack codes are spoof. No inferred labels are used.
- The `datasets/client/` preprocessed data and its protocol lists were not included in this original-video experiment.

## Videos by subject

| Subject | Videos |
|---|---:|
| 10 | 154 |
| 11 | 179 |
| 12 | 180 |
| 13 | 182 |
| 14 | 180 |
| 15 | 153 |
| 18 | 179 |
| 2 | 180 |
| 20 | 180 |
| 21 | 180 |
| 22 | 180 |
| 23 | 155 |
| 3 | 180 |
| 4 | 180 |
| 5 | 180 |
| 6 | 180 |
| 7 | 155 |
| 9 | 180 |

## Verified attack categories

| Category | Videos |
|---|---:|
| cropped_paper_mask | 359 |
| lenovo_display_replay | 361 |
| mac_display_replay | 360 |
| quivering_printed_paper | 360 |
| still_printed_paper | 360 |
| uncropped_paper_mask | 180 |
| upper_cut_paper_mask | 360 |

## Video properties

| Property | Summary |
|---|---|
| duration_seconds | min 0.97; median 11.31; max 32.80 |
| fps | min 11.42; median 29.97; max 30.00 |
| frame_count | min 29.00; median 319.00; max 826.00 |
| width | min 360.00; median 640.00; max 1280.00 |
| height | min 480.00; median 640.00; max 1280.00 |

## Unreadable or incomplete videos

No files failed the sampled decode checks.

## Coverage and limitations

The official ROSE-Youtu page describes 4,225 total videos and a 20-subject public release. The local original-video folder is a partial download. The published intra-dataset training partition uses subjects 2, 3, 4, 5, 6, 7, 9, 10, 11, and 12; missing required training subjects in this local inventory: none. The complete published held-out partition is not verified from the local snapshot, so this report does not claim to reproduce the official protocol. Use the recorded subject-disjoint evaluation and consult the official dataset documentation for benchmark splits.
