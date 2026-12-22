"""User messages in English and French."""

from __future__ import annotations

TEMPLATES = {
    "en": {
        "missing": "{column}: value is missing",
        "not_number": "{column}: '{value}' is not a number",
        "bounds": "{column}: {value:g} must be >= {low:g} and <= {high:g}",
        "range": "{column} = {value:g} is outside the training range ({low:g} to {high:g}). "
        "The forecast is an extrapolation and can be absurd: do not use it.",
        "isolated": "No observed market has a similar combination of budgets. "
        "The forecast is less reliable.",
        "min_max": "{column}: the minimum ({low:g}) is above the maximum ({high:g})",
        "domain": "{column}: limits must stay between {low:g} and {high:g}, the observed range",
        "total": "The total budget ({value:g}) must be between {low:g} and {high:g} "
        "to respect the limits of every channel",
    },
    "fr": {
        "missing": "{column} : valeur manquante",
        "not_number": "{column} : « {value} » n'est pas un nombre",
        "bounds": "{column} : {value:g} doit être >= {low:g} et <= {high:g}",
        "range": "{column} = {value:g} est hors du domaine d'entraînement ({low:g} à {high:g}). "
        "La prévision est une extrapolation, parfois absurde : ne l'utilisez pas.",
        "isolated": "Aucun marché observé n'a une combinaison de budgets proche. "
        "La prévision est moins fiable.",
        "min_max": "{column} : le minimum ({low:g}) dépasse le maximum ({high:g})",
        "domain": "{column} : les limites doivent rester entre {low:g} et {high:g}, "
        "le domaine observé",
        "total": "Le budget total ({value:g}) doit être entre {low:g} et {high:g} "
        "pour respecter les limites de chaque canal",
    },
}


def message(key: str, lang: str = "en", **values) -> str:
    """Build one message in the requested language."""
    return TEMPLATES[lang][key].format(**values)
