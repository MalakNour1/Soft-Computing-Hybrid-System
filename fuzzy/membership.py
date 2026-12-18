import numpy as np
import skfuzzy as fuzz

vars_sets = {

    "income": {
        "low":    [-5.0, -5.0, -0.7, -0.2],
        "medium": [-0.7, -0.2,  0.3,  0.8],
        "high":   [ 0.3,  0.8, 15.0, 15.0],
    },

    "age": {
        "young":  [-2.5, -2.5, -0.8, -0.3],
        "middle": [-0.8, -0.3,  0.3,  0.8],
        "senior": [ 0.3,  0.8,  3.0,  3.0],
    },

    "followups": {
        "few":      [1, 1, 2, 3],
        "moderate": [2, 3, 4, 5],
        "many":     [4, 5, 6, 6],
    },

    "satisfaction": {
        "low":    [1, 1, 2, 3],
        "medium": [2, 3, 4],
        "high":   [3, 4, 5, 5],
    },

    "trips": {
        "rare":     [-1.5, -1.5, -0.7, -0.1],
        "regular":  [-0.7, -0.1,  0.4,  1.0],
        "frequent": [ 0.4,  1.0, 11.0, 11.0],
    },

    "passport": {
        "no":  [0, 0, 0.2, 0.5],
        "yes": [0.5, 0.8, 1, 1],
    },
    "product": {
        "basic": [0, 0, 1, 2],
        "premium": [1, 2, 5, 5],
    },
    "married": {
        "no": [0, 0, 0.2, 0.5],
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
    "income":       np.arange(-5.0, 15.0 + 0.001, 0.05),
    "age":          np.arange(-2.5, 3.0 + 0.001, 0.05),
    "followups":    np.arange(1, 6.01, 0.05),
    "satisfaction": np.arange(1, 5.01, 0.05),
    "trips":        np.arange(-1.5, 11.0 + 0.001, 0.05),
    "passport":     np.arange(0, 1.001, 0.01),
    "product": np.arange(0, 5.001, 0.05),
    "married": np.arange(0, 1.001, 0.01),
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
    print(fuzzify({"income": -0.2, "age": 0.0, "followups": 4, "satisfaction": 4, "trips": -0.1, "passport": 1}))