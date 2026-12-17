"""The airfoil tests were written against the original model settings (51 mm
prop, LW-PLA, linkage-driven elevons, no winglets, the old objective weights),
which a stored optimum.json also assumes.  The module defaults are now
pod_abs_65's (and pod_abs_v3's GPS), so pin the old ones here."""
import pytest

import airfoil.airfoil_model as am

_PINNED = dict(PROP="51mm_tri", MATERIAL="lwpla", DIRECT_DRIVE=False, WINGLET=False,
               MAX_V_STALL=8.0, SCORE_WEIGHT=1.0, ROLL_WEIGHT=1.0, AGILITY_WEIGHT=0.01,
               GROWTH_WEIGHT=1.0, EFFICIENCY_WEIGHT=0.1 / 9.0, DEPARTURE_WEIGHT=2.0,
               # no GPS over the board (pod_abs_v3's): neither its mass nor its room
               GPS_ON_FC=None, PAYLOAD_MASS=0.0,
               # nor pod_abs_v4's reinforced nacelles
               NACELLE_REINFORCE_VOLUME=0.0,
               FIXED_MASS=am.FIXED_MASS - am.PAYLOAD_MASS)


@pytest.fixture(autouse=True)
def original_model_settings():
    names = list(_PINNED) + ["PROP_DIAMETER", "THRUST_PER_MOTOR", "FILAMENT_DENSITY"]
    saved = {n: getattr(am, n) for n in names}
    am.use_prop("51mm_tri")
    am.use_material("lwpla")
    for n, v in _PINNED.items():
        setattr(am, n, v)
    yield
    for n, v in saved.items():
        setattr(am, n, v)
