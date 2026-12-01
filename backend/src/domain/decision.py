"""Handoff criterion for 纸纤维近红外解混."""


RULE = {"metric": 'relative_error', "operator": '<=', "threshold": 0.08,
        "success_action": 'publish_fiber_basis', "fallback_action": 'rescan_mixed_bales'}


def handoff(result):
    value = result["metrics"][RULE["metric"]]
    eligible = value <= RULE["threshold"]
    return {
        **RULE, "observed": value, "eligible": eligible,
        "action": RULE["success_action"] if eligible else RULE["fallback_action"],
        "review_ids": [row["id"] for row in result["records"] if row["review"]],
    }
