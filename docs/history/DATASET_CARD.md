# RoadGuard Unified Dataset v1.0 — candidate inventory

> Historical records through Step 23. For the latest release see [project status](../../PROJECT_STATUS.md).

## 17 December 2026 · Evaluation provenance

Steps 20–22 preserved the frozen Czech partitions, labels and class mapping. The 425 validation frames contain 29 D40 boxes on 23 frames. External checkpoints may have seen Czech source images. Validation scores for them are exploratory. The Step 23 private package contains the known validation reference Czech_001278.jpg and no internal test images. No local field dataset has been claimed. Collect new examples with location-separated evaluation groups and label them before scoring.



<!-- RoadGuard Step 17, validation review, 2026-12-14 -->

## Frozen Czech subset · Verified through 14 December 2026

RDD2022 Czech was extracted from Figshare file 38030910. The inventory passed ZIP integrity checks and matched the published image counts. The 2,829 labeled-source images contain 1,745 boxes and 1,757 empty annotations. The separate 709-image official test release lacks XML labels.

| Partition | Images | 0 D00 | 1 D10 | 2 D20 | 3 D40 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 1,976 | 694 | 281 | 113 | 138 |
| Validation | 425 | 147 | 59 | 24 | 29 |
| Internal test, reserved | 428 | 147 | 59 | 24 | 30 |

Counts in class columns are annotations. The split audit found zero cross-partition matches among 974 checked visual pairs. The manifest is `data/processed/rdd2022_czech_split_v1/split_manifest.csv`. Preserve membership and class IDs. Step 17 read the 425-image validation split with zero corrupt images. It contains 263 backgrounds with no labels of any class and 402 frames without D40. The latter can contain cracks. The external model's training project uses Czech imagery for validation. Its results here are exploratory.

## Original candidate inventory

Publisher metadata review, 6 December 2026. The version name is reserved for the first frozen release. The frozen Czech results above supersede the initial estimates for that subset.

| Candidate | Published evidence | Consequence for the first experiment |
| --- | --- | --- |
| RDD2022 | 47,420 images across six countries. The four challenge classes are D00 longitudinal crack, D10 transverse crack, D20 alligator crack and D40 pothole. Training labels use Pascal VOC XML. The official test release has images only. The catalog lists CC BY 4.0. | Use labeled training images for a grouped internal train/validation/test split. The published country archives range from 152.8 MB for China Drone to 9.9 GB for Norway. Check exact bytes and extracted size for the selected release. |
| SVRDD | The authors report 8,000 street-view images. The labels include longitudinal, transverse and alligator cracks, potholes, longitudinal and transverse patches, and manhole covers. Zenodo lists VOC and YOLO archives at about 2.9 GB each, CC BY 4.0 and additional Baidu imagery terms. | Inspect one representation. Check terms before use or publication of images. Verify the label map, distribution by district and available splits. A generic manhole or patch label does not establish its condition. |
| Attain v1 | The authors report 2,293 images and 19,761 instances. Mendeley lists ten distress categories and CC BY 4.0. The label description groups longitudinal and transverse cracking as linear cracks. It also includes block cracks, weathering, raveling, lane/shoulder drop-off, manholes, faded markings, patching/utility cuts, alligator cracks and potholes. | Inspect the three subsets and their actual class IDs, severity encoding, overlap, annotation geometry and archive sizes. A linear-crack label cannot supervise directional crack classes without relabeling. |

### Sources

- RDD2022 challenge rules and test-label availability. [Challenge data](https://crddc2022.sekilab.global/data/)
- RDD2022 annotation format and country package sizes. [Authors' repository](https://github.com/sekilab/RoadDamageDetector)
- Acquisition update, 6 December 2026. The Academy received HTTP 403 from the S3 Czech URL. Figshare lists the combined release at 12.35 GB. The replacement downloader copies the Czech image and XML bytes without re-encoding them. Its recorded SHA-256 covers the locally assembled subset. [Published archive](https://figshare.com/ndownloader/files/38030910)
- The Czech subset is the first acquisition for validating the pipeline. Figure 4 reports 2,829 training images, 709 official test images and 1,745 training instances across the four challenge categories. The archive inventory will also count source labels outside those categories. [Authors' paper, Figure 4](https://arxiv.org/pdf/2209.08538)
- RDD2022 published count and license. [NLM Dataset Catalog](https://datasetcatalog.nlm.nih.gov/dataset?q=0002744249)
- SVRDD archive sizes, formats and use conditions. [Zenodo record](https://zenodo.org/records/10100129)
- SVRDD sample counts, collection and categories. [Authors' data paper](https://www.nature.com/articles/s41597-024-03263-7)
- Attain v1 counts, label descriptions and license. [Mendeley Data](https://data.mendeley.com/datasets/nykrzdm74f/1)
- Attain subset structure. [Authors' data paper](https://www.sciencedirect.com/science/article/pii/S2352340925004378)

### Release criteria

1. Record versioned source URLs, exact transfer sizes, hashes, local file counts, public labels for each split and attribution terms. Preserve original archives separately from derived labels. Check disk space for both compressed and extracted copies.
2. Audit representative images and original annotations from each source. Document each source's label coverage and the distinction between a verified negative image and an image with missing annotations. Confirm any polygon or mask availability from the files.
3. Decode images and validate class IDs, image dimensions and nondegenerate bounding boxes. Document corrupt files and excluded records. Review overlays after conversion to normalized YOLO coordinates.
4. Keep exact duplicates, near-duplicates, and frames from the same identifiable drive or road segment in one split. Record grouping limitations and cross-split audit results. Keep any external evaluation source out of model development.
5. Freeze source and split manifests. Apply augmentation only during training. Finalize counts for each source, class and split. Publish only imagery and derived materials permitted by the applicable terms.

Candidate extensions include additional labeled distress types from Attain. Normal repairs and ordinary manhole covers must remain distinguishable from confirmed defects. Independent Azerbaijani imagery has yet to be collected.
