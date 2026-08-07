"""KG-native typology definitions.

Each typology in this package is pure data: a function `definition()` that
returns a `TypologyDefinition`. The detection engine (`amlkg.kg.engine.DetectionEngine`)
reads these definitions and runs the appropriate matching algorithm.

Adding a typology: write a new module here that returns a TypologyDefinition,
then register it in `registry.py`.
"""

from amlkg.typologies_kg.registry import (
    DEFINITIONS,
    build_typology_kg_definitions,
    get_definition,
    run_all_definitions,
)

__all__ = [
    "DEFINITIONS",
    "build_typology_kg_definitions",
    "get_definition",
    "run_all_definitions",
]
