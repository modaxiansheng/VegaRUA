"""Condition on visible requests only. Shared skills literally call the same baseline."""
def changed(language):
    text=' '.join(language.strip(' .?!').casefold().split())
    if any(noun in text for noun in ('basket','microwave','pudding','book')):return True
    if 'drawer' in text and ('close' in text or 'inside' in text):return True
    if 'bowl' in text and 'and place' in text:
        return 'between' in text or 'next to the cookies box' in text or 'next to the plate' in text
    if 'bowl' in text and ('top of' in text or 'stove' in text):return True
    if 'stove' in text and ('push' in text or ('turn on' in text and 'moka' not in text)):return True
    return False
