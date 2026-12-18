"""
Burn-Ex
MET-Based Calorie Calculator

Stage 3:
Exercise + Intensity + Body Weight + Duration
                ↓
             MET value
                ↓
        Estimated Calories
"""

# ============================================================
# MET VALUES
# Based on the 2024 Adult Compendium of Physical Activities
# ============================================================

MET_VALUES = {

    # Bodyweight resistance:
    # squat, push-up, crunch, etc.
    "bodyweight_general": 3.0,

    # High-intensity bodyweight resistance
    "bodyweight_high": 6.5,

    # Resistance training involving squats/deadlifts
    "squat_resistance": 5.0,

    # Multiple resistance exercises, 8-15 reps
    "resistance_multiple": 3.5,

    # Vigorous weight/resistance training
    "resistance_vigorous": 6.0,
}


# ============================================================
# EXERCISE -> MET CATEGORY
# ============================================================

EXERCISE_MET_CATEGORY = {

    "squat": {
        "low": "bodyweight_general",
        "moderate": "squat_resistance",
        "high": "bodyweight_high",
    },

    "push_up": {
        "low": "bodyweight_general",
        "moderate": "bodyweight_general",
        "high": "bodyweight_high",
    },

    "abs": {
        "low": "bodyweight_general",
        "moderate": "bodyweight_general",
        "high": "bodyweight_high",
    },

    "back": {
        "low": "resistance_multiple",
        "moderate": "resistance_multiple",
        "high": "resistance_vigorous",
    },

    "bicep_curl": {
        "low": "resistance_multiple",
        "moderate": "resistance_multiple",
        "high": "resistance_vigorous",
    },

    "shoulder": {
        "low": "resistance_multiple",
        "moderate": "resistance_multiple",
        "high": "resistance_vigorous",
    },

    "tricep": {
        "low": "resistance_multiple",
        "moderate": "resistance_multiple",
        "high": "resistance_vigorous",
    },
}


# ============================================================
# GET MET
# ============================================================

def get_met(exercise, intensity="moderate"):

    exercise = exercise.lower().strip()
    intensity = intensity.lower().strip()

    if exercise not in EXERCISE_MET_CATEGORY:
        raise ValueError(
            f"Unsupported exercise: {exercise}"
        )

    if intensity not in ("low", "moderate", "high"):
        raise ValueError(
            "Intensity must be: low, moderate, or high"
        )

    category = EXERCISE_MET_CATEGORY[
        exercise
    ][intensity]

    return MET_VALUES[category]


# ============================================================
# CALCULATE CALORIES
# ============================================================

def calculate_calories(
    body_weight_kg,
    duration_minutes,
    met
):
    """
    Calculate estimated calories burned.

    Formula:

    Calories =
        MET × 3.5 × body_weight_kg / 200
        × duration_minutes
    """

    if body_weight_kg <= 0:
        raise ValueError(
            "Body weight must be greater than 0."
        )

    if duration_minutes < 0:
        raise ValueError(
            "Duration cannot be negative."
        )

    calories = (
        met
        * 3.5
        * body_weight_kg
        / 200
        * duration_minutes
    )

    return calories


# ============================================================
# COMPLETE CALORIE ESTIMATION
# ============================================================

def estimate_calories(
    exercise,
    body_weight_kg,
    duration_minutes,
    intensity="moderate"
):
    """
    Complete Burn-Ex MET estimation.

    Returns:
        MET value
        Estimated calories
    """

    met = get_met(
        exercise,
        intensity
    )

    calories = calculate_calories(
        body_weight_kg,
        duration_minutes,
        met
    )

    return {
        "exercise": exercise,
        "intensity": intensity,
        "body_weight_kg": body_weight_kg,
        "duration_minutes": duration_minutes,
        "met": met,
        "calories": calories,
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    result = estimate_calories(
        exercise="bicep_curl",
        body_weight_kg=70,
        duration_minutes=10,
        intensity="high"
    )

    print("=" * 50)
    print("BURN-EX MET CALORIE CALCULATOR")
    print("=" * 50)

    print(
        "Exercise:",
        result["exercise"]
    )

    print(
        "Intensity:",
        result["intensity"]
    )

    print(
        "Body Weight:",
        result["body_weight_kg"],
        "kg"
    )

    print(
        "Duration:",
        result["duration_minutes"],
        "minutes"
    )

    print(
        "MET:",
        result["met"]
    )

    print(
        "Estimated Calories:",
        f"{result['calories']:.2f}",
        "kcal"
    )

    print("=" * 50)