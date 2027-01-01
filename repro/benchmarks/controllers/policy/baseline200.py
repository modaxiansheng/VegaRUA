"""One fixed language dispatch for all development skills. No task or suite ID."""
import re
import sensing
import composed_h
import sequence_d
import oven_c
import food_family

def execute(r,language,views):
    t=' '.join(language.casefold().strip(' .?!').split())
    if 'basket' in t:
        return food_family.run(r,language,views,'menu_pre200')
    if 'microwave' in t:
        return oven_c.execute(r,language,views)
    if 'mug' in t or 'caddy' in t or 'moka' in t or ('drawer' in t and 'close' in t):
        return sequence_d.execute(r,language,views)
    if re.search(r'\bbowl\b.*?\band (?:place|put) it (?:on|onto)\b',t):
        return sensing.solve(r,language,views)
    return composed_h.execute(r,language,views)
