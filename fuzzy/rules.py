import numpy as np
import skfuzzy as fuzz
from membership import vars_sets, x_ranges, get_membership, fuzzify

rules = [
    # high interest
    ([("passport", "yes"), ("income", "high")],                         "high"),
    ([("passport", "yes"), ("trips", "frequent")],                      "high"),
    ([("satisfaction", "high"), ("followups", "many")],                 "high"),
    ([("income", "high"), ("satisfaction", "high")],                    "high"),
    ([("age", "young"), ("passport", "yes"), ("trips", "regular")],     "high"),

    # medium interest
    ([("income", "medium"), ("followups", "moderate")],                 "medium"),
    ([("satisfaction", "medium"), ("trips", "regular")],                "medium"),
    ([("passport", "yes"), ("satisfaction", "medium")],                 "medium"),
    ([("age", "middle"), ("income", "medium")],                         "medium"),
    ([("followups", "many"), ("satisfaction", "low")],                  "medium"),

    # low interest
    ([("passport", "no"), ("income", "low")],                           "low"),
    ([("satisfaction", "low"), ("followups", "few")],                   "low"),
    ([("passport", "no"), ("trips", "rare")],                           "low"),
    ([("income", "low"), ("satisfaction", "low")],                      "low"),
    ([("age", "senior"), ("passport", "no")],                           "low"),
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
        "satisfaction": "PitchSatisfactionScore",
        "trips": "NumberOfTrips",
        "passport": "Passport",
    }
    out = []
    for _, row in df.iterrows():
        inputs = {v: float(row[c]) for v, c in col_map.items()}
        score, s = fuzzy_system(inputs)
        out.append([score, s["low"], s["medium"], s["high"]])
    return np.array(out)


if __name__ == "__main__":
    score, strengths = fuzzy_system({"income": 24000, "age": 35, "followups": 4,"satisfaction": 4, "trips": 3, "passport": 1})
    print("score:", round(score, 2), strengths)