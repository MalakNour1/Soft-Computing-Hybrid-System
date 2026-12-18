import numpy as np
import skfuzzy as fuzz

vars_sets = {

    "income": {
        "low":    [0, 0, 18000, 22000],
        "medium": [19000, 22000, 25000, 28000],
        "high":   [25000, 28000, 100000, 100000],
    },

    "age": {
        "young":  [18, 18, 30, 38],
        "middle": [30, 38, 45, 52],
        "senior": [45, 52, 65, 65],
    },

    "followups": {
        "few":      [0, 0, 2, 3],
        "moderate": [2, 3, 4, 5],
        "many":     [4, 5, 6, 6],
    },

    "satisfaction": {
        "low":    [0, 0, 2, 3],
        "medium": [2, 3, 4],
        "high":   [3, 4, 5, 5],
    },

    "trips": {
        "rare":     [0, 0, 2, 3],
        "regular":  [2, 3, 4, 6],
        "frequent": [4, 6, 25, 25],
    },

    "passport": {
        "no":  [0, 0, 0.2, 0.5],
        "yes": [0.5, 0.8, 1, 1],
    },
    # Output
    "interest": {
        "low":    [0, 0, 20, 40],
        "medium": [20, 40, 60, 80],
        "high":   [60, 80, 100, 100],
    },
}

x_ranges = {
    "income":       np.arange(0, 100001, 100),
    "age":          np.arange(18, 66, 1),
    "followups":    np.arange(0, 6.01, 0.1),
    "satisfaction": np.arange(0, 5.01, 0.1),
    "trips":        np.arange(0, 25.01, 0.1),
    "passport":     np.arange(0, 1.001, 0.01),
    "interest":     np.arange(0, 100.1, 0.5),
}

def get_membership(var, name):
    params = vars_sets[var][name]
    x = x_ranges[var]
    if len(params) == 3:
        return fuzz.trimf(x, params)
    return fuzz.trapmf(x, params)


def fuzzify(vars):
    memberships = dict.fromkeys(vars)
    for var, value in vars.items():
        memberships[var] = {}
        for name in vars_sets[var]:
            m = get_membership(var, name)
            memberships[var][name] = fuzz.interp_membership(x_ranges[var], m, value)
    return memberships

if __name__ == "__main__":
    print(fuzzify({"income": 24000, "age": 35, "followups": 4,"satisfaction": 4, "trips": 3, "passport": 1}))