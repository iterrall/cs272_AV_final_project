# Conflict-Type Analysis

| Method | Conflict | Episodes | Success | Collision | Deadline | Bits | Requests |
|---|---|---:|---:|---:|---:|---:|---:|
| full_communication | closing_gap | 60 | 66.7% | 30.0% | 0.0% | 78.60 | 13.10 |
| full_communication | incoming_merge | 120 | 55.0% | 45.0% | 0.0% | 69.20 | 11.53 |
| full_communication | time_critical_merge | 120 | 43.3% | 56.7% | 0.0% | 13.20 | 2.20 |
| no_communication | closing_gap | 60 | 75.0% | 25.0% | 0.0% | 0.00 | 0.00 |
| no_communication | incoming_merge | 120 | 52.5% | 47.5% | 0.0% | 0.00 | 0.00 |
| no_communication | time_critical_merge | 120 | 43.3% | 56.7% | 0.0% | 0.00 | 0.00 |
| planning_value | closing_gap | 60 | 73.3% | 25.0% | 0.0% | 27.00 | 4.50 |
| planning_value | incoming_merge | 120 | 59.2% | 40.8% | 0.0% | 14.80 | 2.47 |
| planning_value | time_critical_merge | 120 | 43.3% | 56.7% | 0.0% | 6.10 | 1.02 |
| random_driving | closing_gap | 60 | 70.0% | 20.0% | 0.0% | 0.00 | 0.00 |
| random_driving | incoming_merge | 120 | 48.3% | 45.8% | 0.0% | 0.00 | 0.00 |
| random_driving | time_critical_merge | 120 | 26.7% | 55.0% | 18.3% | 0.00 | 0.00 |
| random_request | closing_gap | 60 | 65.0% | 33.3% | 0.0% | 37.90 | 6.32 |
| random_request | incoming_merge | 120 | 55.0% | 45.0% | 0.0% | 34.60 | 5.77 |
| random_request | time_critical_merge | 120 | 43.3% | 56.7% | 0.0% | 6.60 | 1.10 |
| rl_request_policy | closing_gap | 60 | 75.0% | 25.0% | 0.0% | 28.40 | 4.73 |
| rl_request_policy | incoming_merge | 120 | 58.3% | 41.7% | 0.0% | 27.25 | 4.54 |
| rl_request_policy | time_critical_merge | 120 | 43.3% | 56.7% | 0.0% | 5.20 | 0.87 |

## Time-critical deadline integrity

- Time-critical episodes: 720
- Collision/deadline overlap: 0
- Collision-free deadline failures: 22
