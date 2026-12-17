# RDD2022 Czech subset

The labeled Czech training release contains 2,829 images, 1,745 boxes and 1,757 empty annotation files. It also contains 709 official test images without public XML labels. None of those 709 images belongs to the split below.

| Partition | Images | D00 | D10 | D20 | D40 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 1,976 | 694 | 281 | 113 | 138 |
| Validation | 425 | 147 | 59 | 24 | 29 |
| Internal test | 428 | 147 | 59 | 24 | 30 |

Columns after Images count boxes. Class IDs are 0 longitudinal crack, 1 transverse crack, 2 alligator crack and 3 pothole. The one-pass evaluation must keep the original split manifest. The grouping audit checked 974 visual pairs and found no match crossing the split. This does not prove that all routes are independent.

Validation has 263 frames with no annotated damage. It has 402 frames with no D40 ground truth, including frames containing other damage classes. The 29 validation potholes occur in 23 positive frames. Small class support and geographic shift limit the conclusions.

[Source dataset](https://doi.org/10.6084/m9.figshare.21431547.v1) by Deeksha Arya and co-authors, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The private pipeline selected Czech files, converted XML boxes to normalized YOLO labels and assigned grouped partitions. This source release excludes imagery and datasets. See the [source inventory](docs/history/DATASET_CARD.md).
