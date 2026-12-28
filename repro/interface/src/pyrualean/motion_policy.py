# Modified for the anonymous study and offline replay. See NOTICE and SOURCES.json.
# SPDX-License-Identifier: Apache-2.0
from . import grounding, primitives

VERSION = "general-v3"
GUIDE = grounding.GUIDE + primitives.GUIDE_PRIMITIVES + """
robo.place_at and robo.transfer also return verified and evidence:
after the release the item is located again by its description. verified=True: found on the destination's footprint and gone
from where it was picked; False: still at its source or seen off the
destination (see reason); None: it could not be seen or compared.
robo.pull(handle, distance_m) grasps a located handle or bar and moves it in a
straight line, distance_m metres along its outward horizontal normal measured
from depth (a negative distance pushes); it turns nothing. Optional pitch tilts
the hand. It reports travelled_m
(the hand) and moved_m (the handle, located again); success is False when either
is under half the distance, None when the handle was not seen again.
robo.turn(part, angle_deg) grasps a located knob or dial from above and turns
it about the vertical; it reports turned_deg and success.
robo.check_progress() repeats the check for every release so far, low-level
ones over a located destination included, and lists pulls and turns.
finish with success while a release or pull is unconfirmed returns one warning
with the evidence; correct what is False, or call finish again and it is
accepted. On None leave a placed object unless it is seen elsewhere.
"""


def guide():
    """GUIDE, as this run's tools behave (P2_DOUBT_NAMES=1: a doubtful pose is never taken as it is)."""
    from .referent_choice import doubt_form
    if not doubt_form()["names"]:
        return GUIDE
    said = """pick, place_at, pull and turn refuse once a pose whose grounding is ambiguous
or unsatisfied among several instances: pass one of
pose.grounding["candidates"] or repeat the call.
"""
    named = """pick, place_at, pull and turn refuse a pose whose grounding is ambiguous
or unsatisfied among several instances. Its candidates are a dict by name
(.items() lists them): pass pose.grounding["candidates"][name] for your choice.
"""
    assert said in GUIDE
    return GUIDE.replace(said, named)
