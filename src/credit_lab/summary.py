"""Write the results as a markdown table (used for the GitHub Actions job summary).

    python -m credit_lab.summary >> "$GITHUB_STEP_SUMMARY"
"""
import json

from credit_lab.config import REPORTS


def main():
    metrics = json.loads((REPORTS / "metrics.json").read_text())
    log = {r["version"]: r for r in json.loads((REPORTS / "registry_log.json").read_text())}

    print("## Model registry: credit_default\n")
    print("| Version | Model | Validation AUC | Test AUC | Gate | Status |")
    print("|---|---|---|---|---|---|")
    for v in metrics["versions"]:
        mark = " (champion)" if v["version"] == metrics["champion_version"] else ""
        print(f"| v{v['version']}{mark} | {v['description']} | {v['val_auc']:.4f} | "
              f"{v['test_auc']:.4f} | {v['gate']} | {v['status']} |")
    print("\n### Gate decisions\n")
    for version in sorted(log):
        r = log[version]
        print(f"- v{version}: {'promoted' if r['promoted'] else 'rejected'}, {r['reason']}")
    print(f"\nChampion **v{metrics['champion_version']}**, test AUC "
          f"**{metrics['champion_test_auc']:.4f}** on {metrics['test_rows']:,} clients.")


if __name__ == "__main__":
    main()
