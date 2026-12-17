# Decisions

## 17 December 2026

| Choice | Evidence and consequence |
| --- | --- |
| Use the original 640 px YOLO11s first | Best team validation mAP50–95. Freeze D00, D10 and D20 at 0.25, D40 at 0.20, class-aware NMS at 0.70 and a 0.001 floor for benchmark AP. |
| Keep Quito as a named external comparator | The exploratory D40 F1 was 0.385 at 0.25. Quito still missed 19 of 29 labels. Unknown upstream overlap prevents an independent accuracy claim. |
| Keep the RTX host and original camera client | The working iPhone session used this route. Postpone Step 35 so input resizing cannot silently change thin-crack predictions. |
| Count per frame | No validated multi-frame identity tracker is available. Do not add consecutive counts as unique damage. |
| Store only source and reduced evidence in Git | The Academy working tree, raw imagery, field captures, private model package, session codes, server names and network configuration remain outside the release. |
| Present from the team phone | The team has recorded a field demonstration. Keep the private HTTPS connection for live inspection and reserve the recording for offline playback. No public endpoint is required. |
| Keep obstacles separate | Pavement labels cannot validate fallen rocks. Only a separately reviewed and measured visible-obstacle module may expand the label set. |

Previous reasoning and comparisons are in the [decision history](docs/history/DECISIONS.md).
