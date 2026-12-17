# Team 22 GPU budget

> Historical records through Step 23. For the latest release see [project status](../../PROJECT_STATUS.md).

## 17 December 2026 · Additional usage

Step 21 requested one 1g.20gb debug slice for up to 20 minutes in job 192. The OpenCV inference code used the CPU. The log reports completion, but the scheduler's elapsed time and the current balance are unconfirmed. Steps 20, 22 and 23 requested no new GPU jobs. Windows inference runs on the laptop CPU. Do not infer the balance from the time limit.



<!-- RoadGuard 2026-12-14 Step 18 completed, Step 19 protocol -->

## Update on 14 December 2026

The team has not supplied a current fast-slice balance. The initial allocation is historical. Terminal completion messages confirm that the scripts reached their final checks. Scheduler state and billed time must come from accounting.

| Job or step | Slice requested | Evidence | Scheduler elapsed |
| --- | --- | --- | --- |
| 66 | Debug | Pilot and checkpoint recovery passed | Unknown |
| Steps 11–12 | Fast | YOLO11n and YOLO26n completed | Unknown |
| 13 | Debug | Size comparison finished | Unknown |
| 100 and Step 15 | Debug | D40 example export and thresholds finished | Unknown |
| 182 · Step 16 | Fast, 2g.20gb | COMPLETED. The 50 training epochs took 29.7 minutes. | 30.0 min |
| 184 · Step 17 | Debug, 1g.20gb, 20 min limit | COMPLETED. All 425 validation records were paired. | 1.7 min |
| Step 18 | Fast, 2g.20gb, 47 min limit | NO MOSAIC COMPLETE. Actual job ID is in the Step 18 receipt. | Awaiting sacct |
| Step 19 | Debug, 1g.20gb, 15 min limit | Final inference only. No training. | Pending |

The Step 18 time limit was calculated as 1.30 × 29.7 + 8 minutes rounded up. This estimate is separate from billed runtime. Use the IDs in the Step 18 and 19 receipts for accounting. Debug minutes are tracked separately. The current balance cannot be inferred from two jobs.
