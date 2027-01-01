"""Natural language only. Preserve negation, affected object, direction, quantity and target."""
import re,unicodedata
def _strip(x):
    return re.sub(r'^(?:the |an? )+','',x.strip())
def fold(message):
    # Collapse articles locally. Do not discard negation when choosing a relation.
    z=unicodedata.normalize('NFKC',message).casefold().replace('’',"'").strip(' .!?')
    z=' '.join(z.split())
    z=re.sub(r'\byellow(?:-|\s+and\s+)white\b','yellow and white',z)
    z=re.sub(r'\b(?:beside|adjacent to|close to)\b','next to',z)
    z=re.sub(r'\b(?:switch|turn)\s+(?:the )?stove\s+(on|off)\b',r'turn \1 the stove',z)
    z=re.sub(r'^(?:switch|turn) (on|off) (?:the )?stove\b',r'turn \1 the stove',z)
    z=re.sub(r'^(?:grab|lift|take|pick(?: up)?)\s+','pick ',z)
    z=re.sub(r'^(?:place|set)\s+','put ',z)
    z=re.sub(r'\band (?:place|set|put|drop) (?:it |them )?(on|onto|in|into|inside)\b',r'and place it \1',z)
    z=re.sub(r'\binto\b','in',z)
    z=re.sub(r'\bonto\b','on',z)
    # Basket takes one or more coordinated noun phrases. Their order is meaningful.
    m=re.fullmatch(r'(?:put|pick|transfer|move) (.+?) (?:and place it )?(?:in|inside) (?:the )?basket',z)
    if m:
        a=m[1].removeprefix('both ')
        parts=[_strip(x) for x in a.split(' and ')]
        return 'put '+' and '.join(parts)+' in the basket'
    # A relational source followed by a destination. "top drawer" = inside,
    # while "on top of cabinet" = exterior support.
    m=re.fullmatch(r'pick (?:the )?(.*?)\bbowl\b (.+?) and place it on (?:the )?(plate|saucer)',z)
    if m:
        adj,loc,target=m.groups()
        loc=re.sub(r'\bfrom (?:the )?table center\b','from table center',loc)
        loc=re.sub(r'\bfrom (?:the )?(top|middle|bottom) drawer\b',r'in the \1 drawer',loc)
        loc=re.sub(r'^from (?:the )?(?!table center)','on the ',loc)
        loc=re.sub(r'\b(?:the |a )?(?:cookies? box)\b','the cookies box',loc)
        loc=re.sub(r'\bnext to (?:the )?','next to the ',loc)
        loc=re.sub(r'\bbetween (?:the )?(.+?) and (?:the )?(.+)','between the '+r'\1 and the \2',loc)
        return f'pick the {adj}bowl {loc} and place it on the {target}'
    z=re.sub(r"^(?:slide )?open (?:the )?(?:(?:cabinet|dresser)'s )?(top|middle|bottom) (?:drawer|layer of the drawer)",r'open the \1 drawer',z)
    z=re.sub(r'\band (?:place|set|put) (.+?) (?:in it|in the drawer|inside)$',r'and put \1 inside',z)
    z=re.sub(r'\bon (?:the )?top of (?:the )?(?:drawer|cabinet)\b','on the top of the drawer',z)
    z=re.sub(r'\bon (?:the )?top of (?:the )?plate\b','on the plate',z)
    z=re.sub(r"\bto (?:the )?stove's front\b",'to the front of the stove',z)
    if z.startswith('move ') and 'front of' in z:
        z='push '+z[5:]
    z=re.sub(r' and place it in (?:the )?back compartment$',' and place it in the back compartment of the caddy',z)
    z=re.sub(r' in (?:the )?back compartment of (?:the )?caddy$',' in the back compartment of the caddy',z)
    return z

def route(z):
    if 'basket' in z:return 'basket'
    if 'microwave' in z:return 'microwave'
    if re.search(r'\bbowl\b.+\band place it on the (?:plate|saucer)$',z):return 'spatial'
    if 'drawer' in z and 'close' in z:return 'store'
    if 'caddy' in z:return 'organize'
    if 'mug' in z and 'plate' in z:return 'serve'
    if 'stove' in z and ('moka' in z or 'pan' in z):return 'cook'
    return 'kitchen'

def mug_colors(z):
    found=re.findall(r'(yellow and white|white|red|yellow) mug (?:on|onto) (?:the )?(?:(left|right) )?plate',z)
    if not found:return None
    pairs=[(side,col.split()[0]) for col,side in found]
    if len(pairs)==1 and not pairs[0][0]:return (pairs[0][1],)
    if len(pairs)==2 and set(dict(pairs))=={'left','right'}:
        return tuple(dict(pairs)[k] for k in ('left','right'))
    return None
