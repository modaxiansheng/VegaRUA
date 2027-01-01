"""Reuse the picture routines shipped with the interface. The PNG encoder is from the same renderer."""
import base64,io,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'interface/src'))
from pyrualean.referent_choice import about_order,marked,montage,fitted,WARNING,tag_of,crop_of
def data_uri(picture):
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
