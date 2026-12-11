# Phase 4 Residual & Slice Error Analysis (OOT Fold 3: Sep–Oct 2025)

## Overall OOT Performance (`full` schema, tuned `HistGBR_log1p`)
- **RMSE:** $649.96
- **MAE:** $155.62
- **MedAE:** $64.94
- **R²:** 0.8186
- **MAPE:** 6.55%

## Error by Equipment
| Equipment | Count | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Dry Van | 5,360 | $666.58 | $140.11 | 0.7951 |
| Flatbed | 1,770 | $531.70 | $162.81 | 0.8770 |
| Reefer | 2,393 | $690.50 | $185.04 | 0.8191 |

## Error by Distance Bucket
| Distance Bucket | Count | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| 0-300 mi | 780 | $108.11 | $31.84 | 0.6703 |
| 300-800 mi | 3,126 | $278.28 | $78.54 | 0.4963 |
| 800-1500 mi | 2,916 | $632.35 | $156.24 | 0.2626 |
| 1500+ mi | 2,701 | $982.20 | $279.91 | 0.3600 |
