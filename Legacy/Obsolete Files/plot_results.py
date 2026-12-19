import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("results/experiments.csv")

summary = data.groupby("configuration")["displacement"].agg(
    ["mean", "std"]
)

plt.figure(figsize=(10, 6))
# Idk why I created this tbh
# Ik I have to present results in a graph someday but this is just sad
plt.bar(
    summary.index,
    summary["mean"],
    yerr=summary["std"],
    capsize=5
)

plt.ylabel("Displacement (m)")
plt.xlabel("Morphology")
plt.title("Soft Robot Morphology Comparison")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig("results/morphology_comparison.png", dpi=300)
plt.show()
