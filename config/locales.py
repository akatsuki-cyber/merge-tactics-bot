"""
Multi-language UI label and template registry preparation (Lot C).

Currently `es` (Spanish) is active and calibrated with the existing templates in
`templates/`. Skeletons for `en` and `fr` allow adding localized templates later
without touching vision or loop logic.
"""

from dataclasses import dataclass

DEFAULT_LOCALE = "es"


@dataclass(frozen=True)
class LocaleSpec:
    code: str
    label: str
    deploy_phase: str
    battle_phase: str
    play_button: str
    sell_button: str
    play_again_button: str
    quit_button: str
    calibrated: bool = False


LOCALES = {
    "es": LocaleSpec(
        code="es",
        label="Español (calibrated)",
        deploy_phase="Fase de despliegue",
        battle_phase="Fase de batalla",
        play_button="Batalla",
        sell_button="Vender",
        play_again_button="Jugar de nuevo",
        quit_button="Abandonar",
        calibrated=True,
    ),
    "en": LocaleSpec(
        code="en",
        label="English (skeleton)",
        deploy_phase="Deploy Phase",
        battle_phase="Battle Phase",
        play_button="Battle",
        sell_button="Sell",
        play_again_button="Play Again",
        quit_button="Leave",
        calibrated=False,
    ),
    "fr": LocaleSpec(
        code="fr",
        label="Français (skeleton)",
        deploy_phase="Phase de déploiement",
        battle_phase="Phase de combat",
        play_button="Combat",
        sell_button="Vendre",
        play_again_button="Rejouer",
        quit_button="Quitter",
        calibrated=False,
    ),
}


def get_locale(code=None):
    """Return the `LocaleSpec` for `code`, defaulting to `DEFAULT_LOCALE`."""
    key = (code or DEFAULT_LOCALE).strip().lower()
    if key not in LOCALES:
        valid = ", ".join(sorted(LOCALES))
        raise ValueError(f"Unknown locale '{code}'. Valid options: {valid}")
    return LOCALES[key]
