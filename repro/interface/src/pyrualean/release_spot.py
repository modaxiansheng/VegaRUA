# Modified for the anonymous study and offline replay. See NOTICE and SOURCES.json.
# SPDX-License-Identifier: Apache-2.0
"""Choose where to release on a measured destination: any surface or open container.

No container-specific motion: the release point comes from the destination's
measured footprint and from where earlier releases already landed on it.
"""
import math


def _get(pose, key):
    return pose.get(key) if isinstance(pose, dict) else getattr(pose, key, None)


def free_spot(dest, item_width, used=()):
    """A release target on dest, as a location dict for grasp_motion.place.

    The centre when nothing was released there before. Otherwise the point on
    the footprint's axes nearest the centre that is one item width clear of
    every earlier release, or failing that the point farthest from them.
    """
    x, y, z = _get(dest, "center_xyz")
    spot = dict(found=True, center_xyz=(x, y, z), top_z=_get(dest, "top_z"))
    if not used:
        return spot
    width = _get(dest, "width_m") or 0.
    length = _get(dest, "length_m") or width
    a = math.radians(_get(dest, "long_axis_deg") or 0.)
    reach = [max(0., side/2 - item_width/2) for side in (length, width)]
    options = [(0., 0.)]
    for t in (.5, 1.):
        for sign in (1, -1):
            options += [(sign*t*reach[0], 0.), (0., sign*t*reach[1])]
    points = [(x + u*math.cos(a) - v*math.sin(a), y + u*math.sin(a) + v*math.cos(a))
              for u, v in options]

    def clearance(p):
        return min(math.dist(p, q) for q in used)

    clear = [p for p in points if clearance(p) >= item_width]
    px, py = clear[0] if clear else max(points, key=clearance)
    return dict(spot, center_xyz=(px, py, z))
