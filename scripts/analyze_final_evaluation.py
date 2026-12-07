import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "outputs/final_evaluation"
)
report_dir = run_dir / "report"
report_dir.mkdir(parents=True, exist_ok=True)

with (run_dir / "episodes.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))


def number(row, key):
    value = row.get(key, "")
    return 0.0 if value in ("", None) else float(value)


def boolean(row, key):
    return row.get(key, "").lower() in {"true", "1", "yes"}


def summarize(group):
    count = len(group)

    return {
        "episode_count": count,
        "task_success_rate": sum(
            boolean(row, "task_success") for row in group
        ) / count,
        "collision_rate": sum(
            boolean(row, "collision") for row in group
        ) / count,
        "deadline_failure_rate": sum(
            number(row, "deadline_failures") > 0 for row in group
        ) / count,
        "merge_success_rate": sum(
            number(row, "merge_successes") > 0 for row in group
        ) / count,
        "net_reward_mean": sum(
            number(row, "net_reward") for row in group
        ) / count,
        "transmitted_bits_mean": sum(
            number(row, "transmitted_bits") for row in group
        ) / count,
        "request_count_mean": sum(
            number(row, "request_count") for row in group
        ) / count,
        "steps_mean": sum(
            number(row, "steps") for row in group
        ) / count,
    }


metric_fields = [
    "episode_count",
    "task_success_rate",
    "collision_rate",
    "deadline_failure_rate",
    "merge_success_rate",
    "net_reward_mean",
    "transmitted_bits_mean",
    "request_count_mean",
    "steps_mean",
]


def group_value(row, field):
    value = row.get(field, "")

    if field in {
        "communication_cost_per_message",
        "target_distance",
        "relative_speed",
    }:
        return f"{float(value):g}"

    return value


def write_summary(filename, source_rows, fields):
    groups = defaultdict(list)

    for row in source_rows:
        key = tuple(group_value(row, field) for field in fields)
        groups[key].append(row)

    output_rows = []

    for key, group in sorted(groups.items(), key=lambda item: tuple(
        str(value) for value in item[0]
    )):
        result = dict(zip(fields, key))
        result.update(summarize(group))
        output_rows.append(result)

    output_path = report_dir / filename

    with output_path.open("w", newline="") as f:
        fieldnames = fields + metric_fields
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    return output_rows


cost_summary = write_summary(
    "summary_by_cost.csv",
    rows,
    ["method", "communication_cost_per_message"],
)

zero_cost_rows = [
    row
    for row in rows
    if abs(number(row, "communication_cost_per_message")) < 1e-9
]

conflict_summary = write_summary(
    "summary_by_conflict.csv",
    zero_cost_rows,
    ["method", "conflict_type"],
)

density_summary = write_summary(
    "summary_by_density.csv",
    zero_cost_rows,
    ["method", "traffic_density"],
)

distance_summary = write_summary(
    "summary_by_distance.csv",
    zero_cost_rows,
    ["method", "target_distance"],
)

speed_summary = write_summary(
    "summary_by_relative_speed.csv",
    zero_cost_rows,
    ["method", "relative_speed"],
)


plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
})


def save_cost_plot(metric, ylabel, filename):
    figure, axis = plt.subplots(figsize=(7, 4.5))

    methods = sorted({row["method"] for row in cost_summary})

    for method in methods:
        values = [
            row for row in cost_summary
            if row["method"] == method
        ]
        values.sort(
            key=lambda row: float(
                row["communication_cost_per_message"]
            )
        )

        axis.plot(
            [
                float(row["communication_cost_per_message"])
                for row in values
            ],
            [float(row[metric]) for row in values],
            marker="o",
            linewidth=2,
            label=method,
        )

    axis.set_xlabel("Communication cost per message")
    axis.set_ylabel(ylabel)
    axis.set_title(ylabel + " versus communication cost")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(
        report_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def save_category_plot(summary, category, metric, ylabel, filename):
    figure, axis = plt.subplots(figsize=(7, 4.5))

    methods = sorted({row["method"] for row in summary})
    categories = sorted({
        row[category]
        for row in summary
    })

    x_positions = list(range(len(categories)))

    for method in methods:
        values = {
            row[category]: float(row[metric])
            for row in summary
            if row["method"] == method
        }

        axis.plot(
            x_positions,
            [values.get(category_value, float("nan"))
             for category_value in categories],
            marker="o",
            linewidth=2,
            label=method,
        )

    axis.set_xticks(x_positions)
    axis.set_xticklabels(categories)
    axis.set_xlabel(category.replace("_", " ").title())
    axis.set_ylabel(ylabel)
    axis.set_title(f"{ylabel} by {category.replace('_', ' ')}")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(
        report_dir / filename,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


save_cost_plot(
    "task_success_rate",
    "Task success rate",
    "report_task_success_vs_cost.png",
)

save_cost_plot(
    "collision_rate",
    "Collision rate",
    "report_collision_rate_vs_cost.png",
)

save_cost_plot(
    "net_reward_mean",
    "Mean net reward",
    "report_net_reward_vs_cost.png",
)

save_category_plot(
    conflict_summary,
    "conflict_type",
    "task_success_rate",
    "Task success rate",
    "report_success_by_conflict.png",
)

save_category_plot(
    density_summary,
    "traffic_density",
    "task_success_rate",
    "Task success rate",
    "report_success_by_density.png",
)

save_category_plot(
    distance_summary,
    "target_distance",
    "task_success_rate",
    "Task success rate",
    "report_success_by_distance.png",
)

save_category_plot(
    speed_summary,
    "relative_speed",
    "task_success_rate",
    "Task success rate",
    "report_success_by_relative_speed.png",
)

print(f"Saved report tables and plots to: {report_dir}")