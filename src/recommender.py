"""
Decision logic on top of model predictions.
"""

def risk_level(probability: float) -> str:
    if probability < 0.30:
        return "LOW"
    elif probability < 0.60:
        return "MEDIUM"
    else:
        return "HIGH"


def confidence_level(probability: float) -> str:
    if probability <= 0.20 or probability >= 0.80:
        return "HIGH"
    return "MODERATE"


def recommendation(probability: float) -> str:
    level = risk_level(probability)

    if level == "LOW":
        return "PROCEED"
    elif level == "MEDIUM":
        return "REVIEW"
    else:
        return "AVOID"


def decision_support(probability: float) -> dict:
    return {
        "risk_probability": round(probability, 4),
        "risk_level": risk_level(probability),
        "confidence": confidence_level(probability),
        "recommendation": recommendation(probability),
    }
