"""Dispatch by observable language; the shared branch calls the baseline code verbatim."""
from v200_route import changed
import baseline200, candidate200

def execute(r,language,views):
    policy=candidate200 if changed(language) else baseline200
    return policy.execute(r,language,views)
