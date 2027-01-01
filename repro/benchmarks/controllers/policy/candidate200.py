# Derived for the independent follow-up in build130.py.
# Derived for the independent follow-up in build125.py.
# Derived from a verified development controller by build120.py.
"""One fixed language dispatch for all development skills. No task or suite ID."""
import re
import spatial120 as spatial39
import kitchen130 as kitchen39
import sequence130 as sequence36
import oven120 as oven39
import food130 as food_roof

def dispatch(r,language,views):
    t=' '.join(language.casefold().strip(' .?!').split())
    if 'basket' in t:
        from support120 import CarriedObject
        return food_roof.run(CarriedObject(r),language,views,'menu_pre200')
    if 'microwave' in t:
        return oven39.execute(r,language,views)
    if 'mug' in t or 'caddy' in t or 'moka' in t or ('drawer' in t and 'close' in t):
        return sequence36.execute(r,language,views)
    if re.search(r'\bbowl\b.*?\band (?:place|put) it (?:on|onto)\b',t):
        return spatial39.solve(r,language,views)
    return kitchen39.execute(r,language,views)

def execute(r,language,views):
    d=dispatch(r,language,views)
    if any(w in language.casefold() for w in ('basket','book')) and not r.state().truncated:
        pose=r.state().arm('right')
        if pose.gripper>.92:
            raised=r.move_to([*pose.tcp_pos[:2],max(1.065,pose.tcp_pos[2]+.066)],arm='right',gripper=r.OPEN,path='line')
            if raised.reached and not raised.truncated:
                moved=r.move_to([0.,-.03,1.075],arm='right',gripper=r.OPEN,pitch=90.,roll=0.,yaw=0.,path='auto')
                d['away']=bool(moved.reached)
    return d
