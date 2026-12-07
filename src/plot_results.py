"""Draw the report's evidence figures from aggregate results, without reading the CSV."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def save(fig, out, name):
    """Save one figure at a resolution suitable for the report."""
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=220, facecolor="white")
    plt.close(fig)



def plot_workflow(out, zh):
    """Show when the model uses measurements and when labels are checked."""
    steps = (
        ("训练", "用工艺数据和原始标签训练模型"),
        ("排序", "只用工艺数据给测试记录打分"),
        ("核对", "选前 128 条，再核对原始标签"),
    ) if zh else (
        ("Train", "Fit the model using measurements and original labels"),
        ("Rank", "Score test records using measurements only"),
        ("Check", "Select the top 128 and check the original labels"),
    )
    fig, ax = plt.subplots(figsize=(6.4, 2.65))
    ax.set_axis_off()
    for i, (label, detail) in enumerate(steps):
        y = .82 - i * .32
        ax.text(.11, y, label, transform=ax.transAxes, ha="center", va="center",
                color="white", bbox={"boxstyle": "round,pad=.45", "facecolor": "#245C4C",
                                      "edgecolor": "none"})
        ax.text(.23, y, detail, transform=ax.transAxes, va="center")
        if i < 2:
            ax.annotate("", xy=(.11, y-.24), xytext=(.11, y-.09),
                        xycoords="axes fraction", arrowprops={"arrowstyle": "->"})
    save(fig, out, "review_workflow")


def plot_recall(result, out, zh):
    """Compare the share of original positives found under the fixed review limit."""
    groups = ("all", "counts_only", "without_counts")
    labels = ("全部字段", "只用计数", "去掉计数") if zh else ("All fields", "Counts only", "Without counts")
    tests = ("random", "file_order")
    names = ("随机测试", "文件末段") if zh else ("Random test", "Final rows")
    fig, ax = plt.subplots(figsize=(6.4, 3.35))
    for j, (test, name, color) in enumerate(zip(tests, names, ("#245C4C", "#8A668E"))):
        rows = [result["tests"][test][group]["fixed_budget"] for group in groups]
        values = [100 * row["found"] / row["positives"] for row in rows]
        positions = [i + (j-.5)*.32 for i in range(len(groups))]
        bars = ax.barh(positions, values, height=.28, label=name, color=color)
        ax.bar_label(bars, labels=[f"{value:.1f}%" for value in values], padding=3)
    ax.set(yticks=range(len(groups)), yticklabels=labels, xlim=(0,100),
           xlabel="复查 128 条时的召回率（%）" if zh else "Recall at 128 reviews (%)")
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
    save(fig, out, "recall_by_split")


def main():
    """Generate figures for the data, review lists and model weights."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    parser.add_argument("--fontfile", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = json.loads(args.results.read_text())
    zh = args.language == "zh"
    if args.fontfile:
        font_manager.fontManager.addfont(str(args.fontfile))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(args.fontfile)).get_name()
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.unicode_minus": False})
    main_color, pale, negative = "#245C4C", "#88ACA2", "#8A668E"

    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    shares = [100 * x for x in result["data"]["raw_row_fifths_positive_share"]]
    ax.bar(range(1, 6), shares, width=.58, color=main_color)
    for i, v in enumerate(shares, 1):
        ax.text(i, v + 2, f"{v:.1f}%", ha="center")
    ax.set(xticks=range(1, 6), ylim=(0, 80),
           xlabel="原文件连续五段" if zh else "Consecutive fifths of the raw file",
           ylabel="标签为 1 的占比（%）" if zh else "Share labelled 1 (%)")
    save(fig, args.output, "label_share")

    fig, ax = plt.subplots(figsize=(6.4, 3.05))
    groups = ("without_counts", "counts_only", "all")
    names = ("去掉计数", "只用计数", "全部字段") if zh else ("Without counts", "Counts only", "All fields")
    found = [result["tests"]["random"][key]["fixed_budget"]["found"] for key in groups]
    names = (("随机挑选（期望）",) if zh else ("Random picks (expected)",)) + names
    values = [result["baseline"]["random"]["expected_found_if_random"], *found]
    ax.barh(names, values, color=[pale, pale, pale, main_color])
    for i, v in enumerate(values):
        ax.text(v + 2, i, f"{v:.0f}", va="center")
    ax.set(xlim=(0, 140), xlabel="同样检查 128 条，找出的标签 1 数量" if zh
           else "Records labelled 1 found among 128 reviewed")
    save(fig, args.output, "random_review")

    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    labels = ["随机测试", "文件末段"] if zh else ["Random test", "Final rows"]
    for i, test in enumerate(("random", "file_order")):
        here = result["tests"][test]["all"]["fixed_cutoff"]
        ax.bar(i, here["found"], width=.52, color=main_color, label=("找到标签 1" if zh else "Labelled 1 found") if i == 0 else None)
        ax.bar(i, here["other_flags"], width=.52, bottom=here["found"], color=negative, label=("同时选入标签 0" if zh else "Labelled 0 included") if i == 0 else None)
        ax.text(i, here["reviewed"] + 8, str(here["reviewed"]), ha="center")
    ax.set(ylim=(0, 530), xticks=range(2), xticklabels=labels,
           ylabel="按 0.50 分数线送查的条数" if zh else "Record count above the 0.50 cutoff")
    ax.legend(frameon=False, loc="upper left")
    save(fig, args.output, "cutoff_workload")

    fig, ax = plt.subplots(figsize=(6.4, 2.95))
    weights = result["standardized_coefficients"][:6][::-1]
    values = [x["weight"] for x in weights]
    ax.barh([x["feature"] for x in weights], values,
            color=[main_color if v >= 0 else negative for v in values])
    ax.axvline(0, color="#38463F", lw=.7)
    for i, v in enumerate(values):
        ax.text(v + (.12 if v >= 0 else -.12), i, f"{v:+.2f}",
                ha="left" if v >= 0 else "right", va="center")
    ax.set(xlim=(-4, 4.7), xlabel="标准化输入的模型权重" if zh else "Fitted weight per input standard deviation")
    save(fig, args.output, "weights")
    plot_workflow(args.output, zh)
    plot_recall(result, args.output, zh)


if __name__ == "__main__":
    main()
