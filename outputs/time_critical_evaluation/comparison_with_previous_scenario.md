# Previous Scenario vs Time-Critical Merge

- Previous run: `outputs/final_evaluation`
- New run: `outputs/time_critical_evaluation`

| Method | Cost | Old net reward | New net reward | Delta reward/step | Old collision | New collision | Old success | New success | New deadline failure |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_communication | 0.00 | 2.227 | 0.164 | -0.790 | 17.2% | 0.0% | 12.8% | 33.3% | 66.7% |
| full_communication | 0.01 | 2.173 | 0.090 | -0.790 | 17.2% | 0.0% | 12.8% | 33.3% | 66.7% |
| full_communication | 0.05 | 1.960 | -0.203 | -0.790 | 17.2% | 0.0% | 12.8% | 33.3% | 66.7% |
| full_communication | 0.10 | 1.693 | -0.570 | -0.790 | 17.2% | 0.0% | 12.8% | 33.3% | 66.7% |
| full_communication | 0.25 | 0.893 | -1.670 | -0.790 | 17.2% | 0.0% | 12.8% | 33.3% | 66.7% |
| no_communication | 0.00 | 2.373 | -1.755 | -1.252 | 18.3% | 0.0% | 13.3% | 0.0% | 100.0% |
| no_communication | 0.01 | 2.373 | -1.755 | -1.252 | 18.3% | 0.0% | 13.3% | 0.0% | 100.0% |
| no_communication | 0.05 | 2.373 | -1.755 | -1.252 | 18.3% | 0.0% | 13.3% | 0.0% | 100.0% |
| no_communication | 0.10 | 2.373 | -1.755 | -1.252 | 18.3% | 0.0% | 13.3% | 0.0% | 100.0% |
| no_communication | 0.25 | 2.373 | -1.755 | -1.252 | 18.3% | 0.0% | 13.3% | 0.0% | 100.0% |
| planning_value | 0.00 | 2.291 | -4.046 | -1.726 | 17.2% | 33.3% | 13.3% | 0.0% | 66.7% |
| planning_value | 0.01 | 2.277 | -4.079 | -1.728 | 17.2% | 33.3% | 13.3% | 0.0% | 66.7% |
| planning_value | 0.05 | 2.220 | -4.212 | -1.735 | 17.2% | 33.3% | 13.3% | 0.0% | 66.7% |
| planning_value | 0.10 | 2.149 | -4.379 | -1.744 | 17.2% | 33.3% | 13.3% | 0.0% | 66.7% |
| planning_value | 0.25 | 1.937 | -4.879 | -1.772 | 17.2% | 33.3% | 13.3% | 0.0% | 66.7% |
| random_driving | 0.00 | 2.203 | -5.612 | -2.189 | 24.4% | 40.0% | 30.6% | 20.0% | 80.0% |
| random_driving | 0.01 | 2.203 | -5.612 | -2.189 | 24.4% | 40.0% | 30.6% | 20.0% | 80.0% |
| random_driving | 0.05 | 2.203 | -5.612 | -2.189 | 24.4% | 40.0% | 30.6% | 20.0% | 80.0% |
| random_driving | 0.10 | 2.203 | -5.612 | -2.189 | 24.4% | 40.0% | 30.6% | 20.0% | 80.0% |
| random_driving | 0.25 | 2.203 | -5.612 | -2.189 | 24.4% | 40.0% | 30.6% | 20.0% | 80.0% |
| random_request | 0.00 | 2.198 | 0.399 | -0.708 | 20.0% | 20.0% | 17.2% | 46.7% | 33.3% |
| random_request | 0.01 | 2.172 | 0.369 | -0.708 | 20.0% | 20.0% | 17.2% | 46.7% | 33.3% |
| random_request | 0.05 | 2.067 | 0.246 | -0.708 | 20.0% | 20.0% | 17.2% | 46.7% | 33.3% |
| random_request | 0.10 | 1.936 | 0.093 | -0.708 | 20.0% | 20.0% | 17.2% | 46.7% | 33.3% |
| random_request | 0.25 | 1.543 | -0.367 | -0.708 | 20.0% | 20.0% | 17.2% | 46.7% | 33.3% |

## Interpretation

- Positive delta reward/step means the time-critical scenario produced higher normalized reward.
- A negative delta collision rate is safer.
- A positive delta task-success rate is better.
- Deadline failure is specific to the time-critical scenario.
- Communication cost and transmitted bits should be compared at the same cost.
