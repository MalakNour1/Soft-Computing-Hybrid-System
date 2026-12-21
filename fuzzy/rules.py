import numpy as np
import skfuzzy as fuzz
from fuzzy.membership import vars_sets, x_ranges, get_membership, fuzzify

rules = [
    # high
    ([("passport", "yes"), ("product", "basic")],   "high"),
    ([("passport", "yes"), ("age", "young")],       "high"),
    ([("product", "basic"), ("married", "no")],     "high"),
    ([("passport", "yes"), ("followups", "many")],  "high"),
    ([("age", "young"), ("married", "no")],         "high"),
    # medium
    ([("passport", "yes"), ("product", "premium")], "medium"),
    ([("passport", "no"), ("product", "basic")],    "medium"),
    ([("followups", "moderate"), ("income", "medium")], "medium"),
    ([("age", "middle"), ("income", "low")],        "medium"),
    # low
    ([("passport", "no"), ("product", "premium")],  "low"),
    ([("age", "senior"), ("married", "yes")],       "low"),
    ([("income", "high"), ("product", "premium")],  "low"),
    ([("followups", "few"), ("passport", "no")],    "low"),
    ([("married", "yes"), ("passport", "no")],      "low"),
]


def apply_rules(memberships):
    strengths = {name: 0.0 for name in vars_sets["interest"]}
    for antecedents, out_set in rules:
        firing = min(memberships[var][name] for var, name in antecedents)
        strengths[out_set] = max(strengths[out_set], firing)
    return strengths


def defuzzify(strengths):
    x = x_ranges["interest"]
    aggregated = np.zeros_like(x, dtype=float)
    for name, strength in strengths.items():
        clipped = np.fmin(strength, get_membership("interest", name))
        aggregated = np.fmax(aggregated, clipped)

    if aggregated.sum() == 0:
        return 50.0
    return fuzz.defuzz(x, aggregated, "centroid")


def fuzzy_system(inputs):
    memberships = fuzzify(inputs)
    strengths = apply_rules(memberships)
    score = defuzzify(strengths)
    return score, strengths


def fuzzy_features(df):
    col_map = {
        "income": "MonthlyIncome",
        "age": "Age",
        "followups": "NumberOfFollowups",
        "passport": "Passport",
        "product": "ProductPitched",
        "married": "IsMarried",
    }
    out = []
    for _, row in df.iterrows():
        inputs = {v: float(row[c]) for v, c in col_map.items()}
        score, s = fuzzy_system(inputs)
        out.append([score, s["low"], s["medium"], s["high"]])
    return np.array(out)


if __name__ == "__main__":
    score, strengths = fuzzy_system({ "income": 0.0,"age": 0.0,"followups": 4,"passport": 1,"product": 1,"married": 0})
    print("score:", round(score, 2))
    print("strengths:", strengths)