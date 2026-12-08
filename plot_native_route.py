"""Make the empirical repair curve and the code-generation ablation figure."""

import json
import os
import tempfile

from native_route_bench import OUT


def run():
    results = json.loads((OUT / "summary.json").read_text())
    factorial = OUT / "render_factorial_summary.json"
    if not factorial.exists():
        raise FileNotFoundError("Complete the matched rendering experiment before plotting")
    conditions = json.loads(factorial.read_text())["conditions"]
    runs = results["runs"]
    with tempfile.TemporaryDirectory(prefix="route-plot-") as setting:
        os.environ.setdefault("MPLCONFIGDIR", setting)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (curve, matrix) = plt.subplots(1, 2, figsize=(10.7, 4.6), layout="constrained")
        policies = (
            ("Exact decision-tree ceiling", "bound", "#586069", "--"),
            ("Information-gain compiler", "active_compile", "#196a9a", "-"),
            ("Random replay compiler", "random", "#b57424", "-"),
            ("DeepSeek selects + writes SQL", "flash_active", "#873ea4", "-"),
            ("DeepSeek proposes date mappings", "flash_factored", "#168467", "-"),
        )
        bound = next(iter(results["holdout_bounds"].values()))
        for name, method, color, line in policies:
            points = []
            for k in range(5):
                record = runs.get(f"holdout/12/{k}/{method}")
                if method == "bound":
                    points.append((k, bound[k] / 9 * 100))
                elif record:
                    points.append((k, record["exact"] / record["worlds"] * 100))
            x, y = zip(*points)
            curve.plot(
                x,
                y,
                linestyle=line,
                marker="o" if method != "bound" else None,
                markersize=4,
                label=name,
                color=color,
            )
        curve.set(
            title="A  Fully repaired SEC connectors",
            xlabel="Authoritative binary replays",
            ylabel="Exact repair (%)",
            xticks=range(5),
            ylim=(0, 104),
        )
        curve.legend(
            frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.18), loc="upper center", ncol=2
        )
        flat = []
        for form in (False, True):
            for seed in (False, True):
                row = conditions[f"form_example_{int(form)}_deployed_{int(seed)}"]
                flat.append((row["faithful_render"], row["worlds"]))
        values = [n / total * 100 for n, total in flat]
        bars = matrix.bar(range(4), values, color=["#168467", "#4286a8", "#a8614f", "#8b548d"])
        matrix.bar_label(bars, labels=[f"{n}/{total}" for n, total in flat], fontsize=9, padding=3)
        matrix.set(
            title="B  SQL preserves the same inferred mapping",
            ylabel="Faithful rendering (%)",
            xticks=range(4),
            xticklabels=["Neither", "Old query", "Form example", "Both"],
            xlabel="Extra context in the SQL-writing prompt",
            ylim=(0, 110),
        )
        for ax in (curve, matrix):
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.18)
            ax.set_axisbelow(True)
        fig.savefig(OUT / "native_route_results.png", dpi=180)
        fig.savefig(
            OUT / "native_route_results.pdf", metadata={"CreationDate": None, "ModDate": None}
        )
        plt.close(fig)


if __name__ == "__main__":
    run()
