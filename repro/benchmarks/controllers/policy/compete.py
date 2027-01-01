"""Train-free visual exception test. Score a spoken request against competing visual descriptions.
No code associated with a task or a specific brand. Does not use language model outputs from other trials.
"""
import os,sys,json,math
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from read_labels import ReadLabels,signature
from retrieve import components,observe,parse
# Common household items are possible distractors, never a menu the policy must choose from.
VOCAB=tuple(sorted(set(w.strip() for w in """
apple|orange|banana|pear|lemon|tomato|carrot|fruit|lettuce|potato|tea|coffee|soda|water|beverage|
milk|coffee creamer|oat milk|chocolate milk|orange juice|apple juice|grape juice|lemonade|
mayonnaise|mustard|ketchup|soy sauce|hot sauce|barbecue sauce|salad dressing|steak sauce|pesto|honey|
tomato paste|tomato sauce|pasta sauce|baked beans|green beans|corn|canned fish|tuna|noodles|
vegetable soup|tomato soup|chicken soup|vegetables|peas|flour|salt|sugar|baking soda|cooking oil|vinegar|
butter|cream cheese|cheese|yogurt|margarine|eggs|ice cream|meat|peanut butter|jam|syrup|spices|pizza|
crackers|cereal|chocolate|pudding|candy|snacks|cocoa|granola bar|cookies|gelatin|dry pasta|rice|
tissues|soap|cleaning supplies|toothpaste|book|box|cup|plate|bowl|pot|pan|kettle|basket|tray|jar|bottle
""".strip().split('|') if w.strip())))
def calibrate(matrix,words,vocab=VOCAB):
    result=[];stats=[]
    for i,q in enumerate(words):
        # A related synonym should not penalize a candidate. Exclude competitors
        # whose principal noun matches or which repeat an entire query.
        mask=np.array([c.split()[-1]!=q.split()[-1] and c not in q and q not in c for c in vocab])
        competitors=matrix[len(words):][mask]
        labels=np.array(vocab)[mask]
        a=competitors.argmax(0)
        winner=competitors[a,np.arange(competitors.shape[1])]
        # Low-confidence, ambiguous evidence leaves the original estimate as-is.
        gap=np.maximum(0.,winner-matrix[i]-.25)
        result.append(matrix[i]-.85*gap)
        stats.append(dict(first=labels[a].tolist(),other=winner.round(3).tolist(),raw=matrix[i].round(3).tolist()))
    return np.vstack(result),stats
class Specific(ReadLabels):
    def score(self,texts,views,objects):
        values,_=super().score(texts+list(VOCAB),views,objects)
        adj,ex=calibrate(values,texts)
        self.notes=dict(exceptions=ex,lexicon=VOCAB,all=values.round(4).tolist())
        return adj,adj[:,:,None]
