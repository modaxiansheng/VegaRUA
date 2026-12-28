# Modified for anonymous replay. Extracts the event decoder from the archived scoring driver.
# SPDX-License-Identifier: Apache-2.0
# Source SHA-256 465c30215c1cf6948f50106b1d33e0aba5fbdafd18a034d9bc5fe1a6335feda4
"""Convert a host-side scoring record into the first-ambiguity and pick fields."""
import math

OBJECT_M, FIXTURE_M = .12, .17
WIDER_M, BESIDE_M, TOP_M, AT_FIXTURE_M = .015, .01, .02, .03
_TEXT, _SHOW = dict(P2_CHOICE="0"), dict(P2_CHOICE_MODE="show")
CAUSE_CELLS = dict(text=_TEXT, show=_SHOW, text_moved=dict(_TEXT, P2_DOUBT_TOOL="all"), show_moved=dict(_SHOW, P2_DOUBT_TOOL="all"),
                   text_warn=dict(_TEXT, P2_DOUBT_WARN="1"))


def fits(measured):
    """Whether a pose can be of the object it was given, by the shapes it had then; None where the
    record says nothing of them."""
    if not measured or not measured["box"]:
        return None
    low, high = measured["box"]
    x, y, _, top = measured["at"]
    size = max((v for v in measured["size"][:2] if v is not None), default=0.)
    beside = max(low[0] - x, x - high[0], low[1] - y, y - high[1])
    at_fixture = measured["fixture"] and measured["fixture"][1] <= AT_FIXTURE_M
    return (size <= math.dist(low[:2], high[:2]) + WIDER_M and beside <= BESIDE_M
            and (not at_fixture or top is None or abs(top - high[2]) <= TOP_M))


def strata_of(doubt):
    flagged = any(doubt["flags"])
    return {"all"} | {name for name, yes in (
        ("plain", not flagged and not doubt["about_order"]), ("order_words", doubt["about_order"]),
        ("flagged", flagged), ("pictured", doubt["pictures"] in ("attached", "failed", "due"))) if yes}


ENTRY = ("taken", "first", "top", "listed", "tool")


def episode(scoring):
    """The quantities of one episode; None where it did not get that far."""
    def known(name, gap):
        return name if gap <= (FIXTURE_M if name in scoring["fixtures"] else OBJECT_M) else None

    def told_apart(name, gap, measured):
        return True if known(name, gap) is None or name in scoring["fixtures"] else fits(measured)
    doubts = scoring["doubts"]
    out = dict(doubt=bool(doubts), picked=False, linked=False, object=None, right=None, right_taken=None,
               strata={"all"}, entry_strata={"all"}, skipped=False, unknown_pick=0,
               clear=False, right_clear=None, misfit_pick=0, unmeasured_pick=0,
               misfit_listed=sum(told_apart(name, gap, m) is False for d in doubts
                                 for (_, name, gap), m in zip(d["shown"], d.get("measured") or [None]*len(d["shown"]))),
               unknown_listed=sum(known(name, gap) is None for d in doubts for _, name, gap in d["shown"]),
               two=[known(name, gap) for name, gap in doubts[0].get("two") or ()] if doubts else [],
               two_right=[known(name, gap) in doubts[0]["unplaced"] for name, gap in doubts[0].get("two") or ()] if doubts else [],
               at_start=all(scoring["held_at_start"]) if scoring.get("held_at_start") else False,
               **dict.fromkeys(ENTRY))
    if not doubts:
        return out
    out.update(strata=strata_of(doubts[0]), skipped=doubts[0]["pictures"] == "skipped")
    pick = next((p for p in scoring["picks"] if not p["refused"] and p["doubts_before"]), None)
    if pick is None:
        return out
    got = known(pick["object"], pick["distance_m"])
    out.update(picked=True, object=got, right=got is not None and got in pick["unplaced"], unknown_pick=int(got is None))
    apart = told_apart(pick["object"], pick["distance_m"], pick.get("measured"))
    out.update(clear=apart is True, right_clear=out["right"] if apart else None, misfit_pick=int(apart is False),
               unmeasured_pick=int(apart is None))
    if "doubt" not in pick:
        return out
    doubt = doubts[pick["doubt"]]
    out.update(linked=True, right_taken=out["right"], entry_strata=strata_of(doubt))
    if "position" in pick:              # else the pose was moved away from every entry
        by_label = {label: known(name, gap) for label, name, gap in doubt["shown"]}

        def where(labels):
            good = [by_label[label] in doubt["unplaced"] for label in labels]
            return "first" if good[0] else "later" if any(good) else "none"
        default, at_first = pick["default"], pick["position"] == 0
        out.update(taken="either" if default is None else "default" if default else "first" if at_first else "other",
                   first=None if default is None and at_first else not default and at_first, top=pick["rank"] == 0,
                   listed=where([s[0] for s in doubt["shown"]]), tool=where(doubt["tool"]))
    return out

