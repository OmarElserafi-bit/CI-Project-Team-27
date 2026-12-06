"""
Git History Contribution Table & Weekly Commits Chart Generator
(Youssef Khayrat — Project Description Page 7 Requirement, Team T27).

Satisfies:
  "Contribution report: each milestone report includes a table generated from the git
   history with every member's commits, active days, code lines added and removed
   (.py, .sh, .yaml, .yml, .toml, .cfg and .ini files; notebooks and other files,
   such as JSON files, split index files and CSV results, listed separately), and
   main files, plus a chart of weekly commits per member. Include the command or
   script that produced them. The teaching team regenerates both from your repository."

Reproduce with:
  python -m src.git_contribution_report
"""

from __future__ import annotations

import argparse
import csv
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils import PROJECT_ROOT

CODE_EXTENSIONS = {".py", ".sh", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
NOTEBOOK_EXTENSIONS = {".ipynb"}

# Canonical Team T27 roster & known git author/email aliases
TEAM_ROSTER = [
    "Omar Elserafi",
    "Mohammed Mahmoud",
    "Moaz Elhawwary",
    "Hazem Khairy",
    "Youssef Khayrat",
]


def canonicalize_member(author_name: str, author_email: str) -> str:
    """Map raw git commit author name/email to the canonical Team T27 member name."""
    key = f"{author_name} {author_email}".lower()
    if "omar" in key or "serafi" in key:
        return "Omar Elserafi"
    if "moham" in key or "nessim" in key or "samy" in key:
        return "Mohammed Mahmoud"
    if "moaz" in key or "hawwary" in key or "hwwary" in key:
        return "Moaz Elhawwary"
    if "hazem" in key or "khairy" in key:
        return "Hazem Khairy"
    if "yousef" in key or "youssef" in key or "khairat" in key or "khayrat" in key:
        return "Youssef Khayrat"
    return author_name.strip() or author_email.strip()


def classify_file_category(rel_path: str) -> str:
    """
    Classify a repository path according to Project Description Page 7:
      - 'code': .py, .sh, .yaml, .yml, .toml, .cfg, .ini
      - 'notebook': .ipynb
      - 'other': JSON run records, split index files, CSV tables, Markdown, etc.
    """
    # Handle git rename syntax like `a/{old => new}.py`
    cleaned = rel_path.strip()
    if "=>" in cleaned and "}" in cleaned:
        cleaned = cleaned.split("=>")[-1].replace("}", "").strip()
    ext = Path(cleaned).suffix.lower()
    if ext in CODE_EXTENSIONS:
        return "code"
    if ext in NOTEBOOK_EXTENSIONS:
        return "notebook"
    return "other"


def parse_git_history(
    repo_dir: Path = PROJECT_ROOT,
    git_executable: str = "git",
    rev_range: str = "HEAD",
) -> dict[str, Any]:
    """
    Parse `git log --no-merges` (for line attribution without double-counting merge commits)
    and `git log` (for total commit counts & weekly commit chart).
    """
    # 1. All commits (including PR merge commits) for commit count, active days & weekly chart
    all_cmd = [
        git_executable,
        "-C",
        str(repo_dir),
        "log",
        rev_range,
        "--date=short",
        "--format=COMMIT|%H|%an|%ae|%ad|%P",
    ]
    all_out = subprocess.check_output(all_cmd, text=True, encoding="utf-8", errors="replace")

    stats: dict[str, dict[str, Any]] = {}
    for m in TEAM_ROSTER:
        stats[m] = {
            "member": m,
            "commits_total": 0,
            "commits_non_merge": 0,
            "active_dates": set(),
            "code_added": 0,
            "code_removed": 0,
            "notebook_added": 0,
            "notebook_removed": 0,
            "other_added": 0,
            "other_removed": 0,
            "file_touches": Counter(),
            "weekly_commits": Counter(),
            "daily_commits": Counter(),
        }

    all_weeks: set[str] = set()
    all_days: set[str] = set()

    for line in all_out.splitlines():
        if not line.startswith("COMMIT|"):
            continue
        _, _sha, aname, aemail, adate, parents = line.split("|", 5)
        member = canonicalize_member(aname, aemail)
        if member not in stats:
            stats[member] = {
                "member": member,
                "commits_total": 0,
                "commits_non_merge": 0,
                "active_dates": set(),
                "code_added": 0,
                "code_removed": 0,
                "notebook_added": 0,
                "notebook_removed": 0,
                "other_added": 0,
                "other_removed": 0,
                "file_touches": Counter(),
                "weekly_commits": Counter(),
                "daily_commits": Counter(),
            }

        is_merge = len(parents.strip().split()) > 1
        stats[member]["commits_total"] += 1
        if not is_merge:
            stats[member]["commits_non_merge"] += 1
        stats[member]["active_dates"].add(adate)

        dt = datetime.strptime(adate, "%Y-%m-%d")
        iso_year, iso_week, _ = dt.isocalendar()
        week_label = f"{iso_year}-W{iso_week:02d}"
        stats[member]["weekly_commits"][week_label] += 1
        stats[member]["daily_commits"][adate] += 1
        all_weeks.add(week_label)
        all_days.add(adate)

    # 2. Non-merge numstat for exact line additions/deletions per file without merge duplication
    numstat_cmd = [
        git_executable,
        "-C",
        str(repo_dir),
        "log",
        rev_range,
        "--no-merges",
        "--ignore-cr-at-eol",
        "--numstat",
        "--date=short",
        "--format=COMMIT|%H|%an|%ae|%ad",
    ]
    numstat_out = subprocess.check_output(numstat_cmd, text=True, encoding="utf-8", errors="replace")

    current_member: str | None = None
    for raw_line in numstat_out.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("COMMIT|"):
            _, _sha, aname, aemail, _adate = line.split("|", 4)
            current_member = canonicalize_member(aname, aemail)
            continue

        if current_member is None:
            continue

        parts = raw_line.split("\t")
        if len(parts) != 3:
            continue
        added_s, removed_s, fpath = parts
        # Binary files show '-' in git numstat
        added = int(added_s) if added_s.isdigit() else 0
        removed = int(removed_s) if removed_s.isdigit() else 0
        cat = classify_file_category(fpath)

        rec = stats[current_member]
        if cat == "code":
            rec["code_added"] += added
            rec["code_removed"] += removed
            rec["file_touches"][fpath] += max(added + removed, 1) * 10
        elif cat == "notebook":
            rec["notebook_added"] += added
            rec["notebook_removed"] += removed
            rec["file_touches"][fpath] += max(added + removed, 1) * 5
        else:
            rec["other_added"] += added
            rec["other_removed"] += removed
            # Weight non-run-log main files higher than individual results/runs/*.json files
            if not fpath.startswith("results/runs/") and not fpath.startswith("checkpoints/"):
                rec["file_touches"][fpath] += 2

    return {
        "members": stats,
        "weeks": sorted(all_weeks),
        "days": sorted(all_days),
    }


def _select_main_files(file_touches: Counter, max_files: int = 4) -> str:
    if not file_touches:
        return "-"
    # Prioritize src/, tests/, configs/, notebooks/ over generated tables/runs
    def _priority(item: tuple[str, int]) -> tuple[int, int]:
        path, score = item
        if path.startswith("src/"):
            tier = 4
        elif path.startswith("tests/"):
            tier = 3
        elif path.startswith("configs/") or path.startswith("notebooks/"):
            tier = 2
        else:
            tier = 1
        return (tier, score)

    ranked = sorted(file_touches.items(), key=_priority, reverse=True)
    return ", ".join(p for p, _ in ranked[:max_files])


def generate_contribution_report(
    repo_dir: Path = PROJECT_ROOT,
    report_dir: Path | None = None,
    tables_dir: Path | None = None,
    figures_dir: Path | None = None,
    git_executable: str = "git",
) -> dict[str, Any]:
    """Generate CSV/Markdown Git contribution tables and the weekly commit chart."""
    rep_dir = report_dir if report_dir is not None else (repo_dir / "report")
    tab_dir = tables_dir if tables_dir is not None else (repo_dir / "results" / "tables")
    fig_dir = figures_dir if figures_dir is not None else (repo_dir / "results" / "figures")
    rep_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    parsed = parse_git_history(repo_dir=repo_dir, git_executable=git_executable)
    member_stats = parsed["members"]
    weeks = parsed["weeks"]
    days = parsed["days"]

    ordered_names = [m for m in TEAM_ROSTER if m in member_stats] + [
        m for m in sorted(member_stats.keys()) if m not in TEAM_ROSTER
    ]

    rows: list[dict[str, Any]] = []
    for name in ordered_names:
        s = member_stats[name]
        rows.append(
            {
                "member": name,
                "commits": int(s["commits_total"]),
                "non_merge_commits": int(s["commits_non_merge"]),
                "active_days": len(s["active_dates"]),
                "code_lines_added": int(s["code_added"]),
                "code_lines_removed": int(s["code_removed"]),
                "notebooks_lines_added": int(s["notebook_added"]),
                "notebooks_lines_removed": int(s["notebook_removed"]),
                "other_files_lines_added": int(s["other_added"]),
                "other_files_lines_removed": int(s["other_removed"]),
                "main_files": _select_main_files(s["file_touches"]),
            }
        )

    fieldnames = list(rows[0].keys())
    csv_report = rep_dir / "m1_git_contribution_table.csv"
    csv_tables = tab_dir / "git_contribution_table.csv"
    for target_csv in (csv_report, csv_tables):
        with open(target_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    md_lines = [
        "# Team T27 — Git Repository Contribution Report",
        "",
        "Generated automatically from repository history via:",
        "```bash",
        "python -m src.git_contribution_report",
        "```",
        "",
        "| Member | Commits (Non-Merge) | Active Days | Code Lines (`+` / `-`) *(py/sh/yaml/toml/cfg/ini)* | Notebooks (`+` / `-`) *(ipynb)* | Other Files (`+` / `-`) *(json/csv/md/splits)* | Main Files Authored |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| **{r['member']}** | {r['commits']} ({r['non_merge_commits']}) | {r['active_days']} | "
            f"+{r['code_lines_added']:,} / -{r['code_lines_removed']:,} | "
            f"+{r['notebooks_lines_added']:,} / -{r['notebooks_lines_removed']:,} | "
            f"+{r['other_files_lines_added']:,} / -{r['other_files_lines_removed']:,} | "
            f"`{r['main_files']}` |"
        )

    md_text = "\n".join(md_lines) + "\n"
    md_report = rep_dir / "m1_git_contribution_table.md"
    md_tables = tab_dir / "git_contribution_table.md"
    md_report.write_text(md_text, encoding="utf-8")
    md_tables.write_text(md_text, encoding="utf-8")

    # Plot Weekly Commits per Member Chart (+ Daily Activity Panel)
    palette = ["#3b82f6", "#10b981", "#f59e0b", "#a855f7", "#ef4444", "#06b6d4"]
    fig, (ax_week, ax_day) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)

    x_w = np.arange(max(len(weeks), 1))
    n_m = max(len(ordered_names), 1)
    bar_w = min(0.8 / n_m, 0.16)

    for idx, name in enumerate(ordered_names):
        counts_w = [int(member_stats[name]["weekly_commits"].get(w, 0)) for w in weeks] if weeks else [0]
        offset = (idx - (n_m - 1) / 2.0) * bar_w
        bars = ax_week.bar(
            x_w + offset,
            counts_w,
            width=bar_w,
            label=name,
            color=palette[idx % len(palette)],
            edgecolor="#1e293b",
        )
        for b, val in zip(bars, counts_w):
            if val > 0:
                ax_week.text(
                    b.get_x() + b.get_width() / 2.0,
                    val + 0.1,
                    str(val),
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )

    max_w = max(
        [int(member_stats[name]["weekly_commits"].get(w, 0)) for name in ordered_names for w in weeks] + [1]
    )
    ax_week.set_ylim(0, max_w * 1.38)
    ax_week.set_xticks(x_w)
    ax_week.set_xticklabels(weeks if weeks else ["No commits"], fontsize=9.5)
    ax_week.set_ylabel("Commits", fontsize=10.5, fontweight="bold")
    ax_week.set_xlabel("ISO Week", fontsize=10.5, fontweight="bold")
    ax_week.set_title("Weekly Commits per Member", fontsize=11.5, fontweight="bold")
    ax_week.grid(axis="y", linestyle="--", alpha=0.35)
    ax_week.legend(fontsize=8.5, loc="upper right", ncol=2)

    # Right panel: Stacked daily commit timeline & code LOC summary
    x_d = np.arange(max(len(days), 1))
    bottom = np.zeros(max(len(days), 1), dtype=np.float64)
    for idx, name in enumerate(ordered_names):
        counts_d = np.array(
            [int(member_stats[name]["daily_commits"].get(d, 0)) for d in days] if days else [0],
            dtype=np.float64,
        )
        ax_day.bar(
            x_d,
            counts_d,
            bottom=bottom,
            width=0.52,
            label=name,
            color=palette[idx % len(palette)],
            edgecolor="#1e293b",
        )
        bottom += counts_d

    ax_day.set_ylim(0, max(float(bottom.max()), 1.0) * 1.18)
    ax_day.set_xticks(x_d)
    ax_day.set_xticklabels(days if days else ["No commits"], rotation=25, ha="right", fontsize=9)
    ax_day.set_ylabel("Commits", fontsize=10.5, fontweight="bold")
    ax_day.set_xlabel("Date (UTC/Local)", fontsize=10.5, fontweight="bold")
    ax_day.set_title("Daily Commit Activity Breakdown (Team T27)", fontsize=11.5, fontweight="bold")
    ax_day.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("CSE473 Computational Intelligence — Team T27 Git Contribution Chart", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    fig_path_main = fig_dir / "fig_git_weekly_commits.png"
    fig_path_report = rep_dir / "fig_git_weekly_commits.png"
    fig.savefig(fig_path_main, dpi=200)
    fig.savefig(fig_path_report, dpi=200)
    plt.close(fig)

    return {
        "rows": rows,
        "csv_path": csv_report,
        "md_path": md_report,
        "figure_path": fig_path_main,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Git contribution table & weekly commit chart.")
    parser.add_argument("--repo", type=Path, default=PROJECT_ROOT, help="Path to git repository root")
    parser.add_argument("--git", type=str, default="git", help="Git executable name or path")
    args = parser.parse_args()

    res = generate_contribution_report(repo_dir=args.repo, git_executable=args.git)
    print(f"Wrote Git contribution table to {res['csv_path']} and chart to {res['figure_path']}")


if __name__ == "__main__":
    main()
