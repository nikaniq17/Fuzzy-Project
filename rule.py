import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Define input variables
chest_pain = ctrl.Antecedent(np.arange(0, 9, 1), 'Chest Pain')
ldl = ctrl.Antecedent(np.arange(40, 221, 1), 'LDL')  # Low-Density Lipoprotein
hdl = ctrl.Antecedent(np.arange(10, 81, 1), 'HDL')   # High-Density Lipoprotein

# Define output variable
risk = ctrl.Consequent(np.arange(0, 11, 1), 'Heart Disease Risk')

# Membership functions
chest_pain['No Pain'] = fuzz.trimf(chest_pain.universe, [0, 1, 2])
chest_pain['Non-Anginal'] = fuzz.trimf(chest_pain.universe, [2, 3, 4])
chest_pain['Atypical'] = fuzz.trimf(chest_pain.universe, [4, 5, 6])
chest_pain['Typical'] = fuzz.trimf(chest_pain.universe, [6, 7, 8])

ldl['Very Healthy'] = fuzz.trimf(ldl.universe, [40, 65, 80])
ldl['Healthy'] = fuzz.trapmf(ldl.universe, [70, 85, 95, 110])
ldl['High'] = fuzz.trapmf(ldl.universe, [100, 115, 125, 140])
ldl['Very High'] = fuzz.trapmf(ldl.universe, [130, 145, 155, 170])
ldl['Extra High'] = fuzz.trimf(ldl.universe, [160, 175, 220])

hdl['Low'] = fuzz.trimf(hdl.universe, [10, 40, 50])
hdl['Healthy'] = fuzz.trimf(hdl.universe, [40, 50, 80])

risk['Healthy'] = fuzz.trimf(risk.universe, [0, 1, 3])
risk['Low'] = fuzz.trimf(risk.universe, [2.5, 4, 5.5])
risk['Medium'] = fuzz.trimf(risk.universe, [5.5, 7, 8.5])
risk['High'] = fuzz.trapmf(risk.universe, [8, 9, 10, 10])

# --- 50 Fuzzy Rules ---
rules = []

# Rules 1–40 (AND conditions)
rules += [
    # HEALTHY combinations
    ctrl.Rule(chest_pain['No Pain'] & ldl['Very Healthy'] & hdl['Healthy'], risk['Healthy']),
    ctrl.Rule(chest_pain['Non-Anginal'] & ldl['Very Healthy'] & hdl['Healthy'], risk['Healthy']),
    ctrl.Rule(chest_pain['Atypical'] & ldl['Very Healthy'] & hdl['Healthy'], risk['Healthy']),
    ctrl.Rule(chest_pain['Typical'] & ldl['Very Healthy'] & hdl['Healthy'], risk['Low']),
    ctrl.Rule(chest_pain['No Pain'] & ldl['Healthy'] & hdl['Healthy'], risk['Healthy']),
    ctrl.Rule(chest_pain['Non-Anginal'] & ldl['Healthy'] & hdl['Healthy'], risk['Healthy']),
    ctrl.Rule(chest_pain['Atypical'] & ldl['Healthy'] & hdl['Healthy'], risk['Low']),
    ctrl.Rule(chest_pain['Typical'] & ldl['Healthy'] & hdl['Healthy'], risk['Low']),

    # LOW RISK combinations
    ctrl.Rule(chest_pain['No Pain'] & ldl['Very Healthy'] & hdl['Low'], risk['Healthy']),
    ctrl.Rule(chest_pain['Non-Anginal'] & ldl['Very Healthy'] & hdl['Low'], risk['Low']),
    ctrl.Rule(chest_pain['Atypical'] & ldl['Very Healthy'] & hdl['Low'], risk['Low']),
    ctrl.Rule(chest_pain['Typical'] & ldl['Very Healthy'] & hdl['Low'], risk['Medium']),
    ctrl.Rule(chest_pain['No Pain'] & ldl['Healthy'] & hdl['Low'], risk['Low']),
    ctrl.Rule(chest_pain['Non-Anginal'] & ldl['Healthy'] & hdl['Low'], risk['Low']),
    ctrl.Rule(chest_pain['Atypical'] & ldl['Healthy'] & hdl['Low'], risk['Medium']),
    ctrl.Rule(chest_pain['Typical'] & ldl['Healthy'] & hdl['Low'], risk['Medium']),
    ctrl.Rule(chest_pain['No Pain'] & ldl['High'] & hdl['Healthy'], risk['Low']),
    ctrl.Rule(chest_pain['Non-Anginal'] & ldl['High'] & hdl['Healthy'], risk['Low']),
    ctrl.Rule(chest_pain['Atypical'] & ldl['High'] & hdl['Healthy'], risk['Low']),
    ctrl.Rule(chest_pain['Typical'] & ldl['High'] & hdl['Healthy'], risk['Medium']),

    # MEDIUM RISK combinations
    ctrl.Rule(chest_pain['No Pain'] & ldl['High'] & hdl['Low'], risk['Low']),
    ctrl.Rule(chest_pain['Non-Anginal'] & ldl['High'] & hdl['Low'], risk['Medium']),
    ctrl.Rule(chest_pain['Atypical'] & ldl['High'] & hdl['Low'], risk['Medium']),
    ctrl.Rule(chest_pain['Typical'] & ldl['High'] & hdl['Low'], risk['High']),
    ctrl.Rule(chest_pain['No Pain'] & ldl['Very High'] & hdl['Healthy'], risk['Low']),
    ctrl.Rule(chest_pain['Non-Anginal'] & ldl['Very High'] & hdl['Healthy'], risk['Medium']),
    ctrl.Rule(chest_pain['Atypical'] & ldl['Very High'] & hdl['Healthy'], risk['Medium']),
    ctrl.Rule(chest_pain['Typical'] & ldl['Very High'] & hdl['Healthy'], risk['Medium']),
    ctrl.Rule(chest_pain['No Pain'] & ldl['Very High'] & hdl['Low'], risk['Medium']),
    ctrl.Rule(chest_pain['Non-Anginal'] & ldl['Very High'] & hdl['Low'], risk['Medium']),
    ctrl.Rule(chest_pain['Atypical'] & ldl['Very High'] & hdl['Low'], risk['High']),
    ctrl.Rule(chest_pain['Typical'] & ldl['Very High'] & hdl['Low'], risk['High']),
    ctrl.Rule(chest_pain['No Pain'] & ldl['Extra High'] & hdl['Healthy'], risk['Medium']),
    ctrl.Rule(chest_pain['Non-Anginal'] & ldl['Extra High'] & hdl['Healthy'], risk['Medium']),
    ctrl.Rule(chest_pain['Atypical'] & ldl['Extra High'] & hdl['Healthy'], risk['High']),
    ctrl.Rule(chest_pain['Typical'] & ldl['Extra High'] & hdl['Healthy'], risk['Medium']),

    # HIGH RISK combinations
    ctrl.Rule(chest_pain['No Pain'] & ldl['Extra High'] & hdl['Low'], risk['Medium']),
    ctrl.Rule(chest_pain['Non-Anginal'] & ldl['Extra High'] & hdl['Low'], risk['High']),
    ctrl.Rule(chest_pain['Atypical'] & ldl['Extra High'] & hdl['Low'], risk['High']),
    ctrl.Rule(chest_pain['Typical'] & ldl['Extra High'] & hdl['Low'], risk['High']),
]

# Rules 41-50 (OR conditions)
rules += [
    ctrl.Rule(ldl['Extra High'] | chest_pain['Typical'], risk['High']),
    ctrl.Rule(ldl['Very High'] | chest_pain['Atypical'], risk['Medium']),
    ctrl.Rule(ldl['High'] | hdl['Low'], risk['Medium']),
    ctrl.Rule(chest_pain['No Pain'] | hdl['Healthy'], risk['Healthy']),
    ctrl.Rule(ldl['Healthy'] | hdl['Healthy'], risk['Low']),
    ctrl.Rule(ldl['Very Healthy'] | hdl['Healthy'], risk['Healthy']),
    ctrl.Rule(chest_pain['Atypical'] | ldl['Very High'], risk['High']),
    ctrl.Rule(chest_pain['Typical'] | hdl['Low'], risk['High']),
    ctrl.Rule(ldl['Extra High'] | hdl['Low'], risk['High']),
    ctrl.Rule(chest_pain['Non-Anginal'] | ldl['High'], risk['Medium']),
]

# Create and simulate control system
system = ctrl.ControlSystem(rules)
simulation = ctrl.ControlSystemSimulation(system)

# A Prediction Function to be imported by Flask app
def compute_risk(cp, ldl_val, hdl_val):
    # Optional: limit the input range to prevent out-of-bound errors
    cp = min(max(cp, 0), 8)
    ldl_val = min(max(ldl_val, 40), 220)
    hdl_val = min(max(hdl_val, 10), 80)

    print(f"Inputs → Chest Pain: {cp}, LDL: {ldl_val}, HDL: {hdl_val}")

    simulation.input['Chest Pain'] = cp
    simulation.input['LDL'] = ldl_val
    simulation.input['HDL'] = hdl_val
    simulation.compute()
    risk_score = simulation.output['Heart Disease Risk']
    if risk_score <= 4:
        label = "Healthy"
    elif risk_score <= 6:
        label = "Low"
    elif risk_score <= 8:
        label = "Medium"
    else:
        label = "High"

    print(f"Output → Risk Score: {risk_score}, Label: {label}")
    return round(risk_score, 2), label

