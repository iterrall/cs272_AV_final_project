# Time-Critical Merge Evaluation

- Seeds: `[100, 101, 102, 103, 104]`
- Scenarios: `3`
- Communication costs: `[0.0, 0.01, 0.05, 0.1, 0.25]`
- Episode rows: `375`

## Aggregate Results

| Method | Cost | Net reward | Collision rate | Task success | Deadline failure | Bits/episode | Requests/episode |
|---|---:|---:|---:|---:|---:|---:|---:|
| full_communication | 0.00 | 0.164 | 0.0% | 33.3% | 66.7% | 44.00 | 7.33 |
| no_communication | 0.00 | -1.755 | 0.0% | 0.0% | 100.0% | 0.00 | 0.00 |
| planning_value | 0.00 | -4.046 | 33.3% | 0.0% | 66.7% | 20.00 | 3.33 |
| random_driving | 0.00 | -5.612 | 40.0% | 20.0% | 80.0% | 0.00 | 0.00 |
| random_request | 0.00 | 0.399 | 20.0% | 46.7% | 33.3% | 18.40 | 3.07 |
| full_communication | 0.01 | 0.090 | 0.0% | 33.3% | 66.7% | 44.00 | 7.33 |
| no_communication | 0.01 | -1.755 | 0.0% | 0.0% | 100.0% | 0.00 | 0.00 |
| planning_value | 0.01 | -4.079 | 33.3% | 0.0% | 66.7% | 20.00 | 3.33 |
| random_driving | 0.01 | -5.612 | 40.0% | 20.0% | 80.0% | 0.00 | 0.00 |
| random_request | 0.01 | 0.369 | 20.0% | 46.7% | 33.3% | 18.40 | 3.07 |
| full_communication | 0.05 | -0.203 | 0.0% | 33.3% | 66.7% | 44.00 | 7.33 |
| no_communication | 0.05 | -1.755 | 0.0% | 0.0% | 100.0% | 0.00 | 0.00 |
| planning_value | 0.05 | -4.212 | 33.3% | 0.0% | 66.7% | 20.00 | 3.33 |
| random_driving | 0.05 | -5.612 | 40.0% | 20.0% | 80.0% | 0.00 | 0.00 |
| random_request | 0.05 | 0.246 | 20.0% | 46.7% | 33.3% | 18.40 | 3.07 |
| full_communication | 0.10 | -0.570 | 0.0% | 33.3% | 66.7% | 44.00 | 7.33 |
| no_communication | 0.10 | -1.755 | 0.0% | 0.0% | 100.0% | 0.00 | 0.00 |
| planning_value | 0.10 | -4.379 | 33.3% | 0.0% | 66.7% | 20.00 | 3.33 |
| random_driving | 0.10 | -5.612 | 40.0% | 20.0% | 80.0% | 0.00 | 0.00 |
| random_request | 0.10 | 0.093 | 20.0% | 46.7% | 33.3% | 18.40 | 3.07 |
| full_communication | 0.25 | -1.670 | 0.0% | 33.3% | 66.7% | 44.00 | 7.33 |
| no_communication | 0.25 | -1.755 | 0.0% | 0.0% | 100.0% | 0.00 | 0.00 |
| planning_value | 0.25 | -4.879 | 33.3% | 0.0% | 66.7% | 20.00 | 3.33 |
| random_driving | 0.25 | -5.612 | 40.0% | 20.0% | 80.0% | 0.00 | 0.00 |
| random_request | 0.25 | -0.367 | 20.0% | 46.7% | 33.3% | 18.40 | 3.07 |

## Best Method at Each Communication Cost

### Cost 0.00
- Highest net reward: `random_request` (0.399)
- Lowest collision rate: `full_communication` (0.0%)
- Highest task success: `random_request` (46.7%)

### Cost 0.01
- Highest net reward: `random_request` (0.369)
- Lowest collision rate: `full_communication` (0.0%)
- Highest task success: `random_request` (46.7%)

### Cost 0.05
- Highest net reward: `random_request` (0.246)
- Lowest collision rate: `full_communication` (0.0%)
- Highest task success: `random_request` (46.7%)

### Cost 0.10
- Highest net reward: `random_request` (0.093)
- Lowest collision rate: `full_communication` (0.0%)
- Highest task success: `random_request` (46.7%)

### Cost 0.25
- Highest net reward: `random_request` (-0.367)
- Lowest collision rate: `full_communication` (0.0%)
- Highest task success: `random_request` (46.7%)

