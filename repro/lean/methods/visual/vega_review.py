"""A visual choice before contact. Only observations and SAM 3 outputs enter the policy."""
import hashlib
import io
from types import MethodType
import numpy as np
from PIL import Image, ImageDraw

class ReviewRequired(RuntimeError):
    pass

def usable(hits, shape):
    result = []
    for hit in hits:
        if not hit.found:
            continue
        m = np.asarray(hit.mask, dtype=bool)
        if m.shape != shape or not m.any():
            raise ValueError('invalid detection')
        if any((m & other.mask).sum() >= .82 * (m | other.mask).sum() for other in result):
            continue
        result.append(hit)
        if len(result) == 6:
            break
    return result

def number(image, x, y, i):
    tile = Image.new('RGB', (13, 14), 'black')
    paint = ImageDraw.Draw(tile)
    paint.text((3, 1), str(i), fill='white')
    paint.rectangle((0, 0, 12, 13), outline='white')
    image.paste(tile.resize((26, 28), resample=Image.Resampling.NEAREST),
                (max(0, min(image.width-26, x)), max(0, min(image.height-28, y))))

def sheet(color, hits):
    original = Image.fromarray(np.asarray(color, dtype=np.uint8))
    w, h = original.size
    n = min(len(hits), 3)
    side = w // n
    image = Image.new('RGB', (w, h+((len(hits)+n-1)//n)*side), 'white')
    image.paste(original)
    pen = ImageDraw.Draw(image)
    boxes = []
    for i, hit in enumerate(hits, 1):
        ys, xs = np.nonzero(hit.mask)
        a, b, c, d = map(int, (xs.min(), ys.min(), xs.max(), ys.max()))
        boxes.append([a, b, c, d])
        for pad, ink in ((2, 'black'), (1, 'white')):
            pen.rectangle((max(0,a-pad), max(0,b-pad), min(w-1,c+pad), min(h-1,d+pad)), outline=ink)
        number(image, a, b-30 if b>=30 else d+2, i)
        span = max(c-a+1, d-b+1, 32)
        margin = max(6, span // 5)
        crop = original.crop((max(0,a-margin), max(0,b-margin), min(w,c+1+margin), min(h,d+1+margin)))
        scale = (side-8) / max(crop.size)
        crop = crop.resize((max(1,round(crop.width*scale)), max(1,round(crop.height*scale))),
                           resample=Image.Resampling.BILINEAR)
        x, y = ((i-1)%n)*side, h+((i-1)//n)*side
        image.paste(crop, (x+(side-crop.width)//2, y+(side-crop.height)//2))
        number(image, x+2, y+2, i)
    data = io.BytesIO()
    image.save(data, format='PNG')
    return data.getvalue(), boxes

class KnownHit:
    def __init__(self, base, hit, source, text):
        self.base, self.hit, self.source, self.text = base, hit, source, text
        self.used = False

    def segment(self, image, *args, **kwargs):
        if self.used:
            return self.base.segment(image, *args, **kwargs)
        if kwargs.get('text_prompt') != self.text or not np.array_equal(self.source, image):
            raise ValueError('primary view or phrase changed')
        self.used = True
        return self.hit

class Review:
    """An explicit choice is valid only after feedback reaches a later model request."""
    def __init__(self, toolkit, native, channel, sam):
        self.native, self.channel, self.sam = native, channel, sam
        self.toolkit = toolkit
        self.events, self.request = [], 0
        self.active, self.serial = None, 0
        robot = toolkit.robo
        self.original = {name:getattr(robot, name) for name in ('locate','segment')}
        self.motion = robot._stateful
        def ask(name):
            def read(obj, text_prompt, camera='cam_head', min_score=.2):
                return self.query(name, text_prompt, camera, min_score)
            return read
        for name in self.original:
            setattr(robot, name, MethodType(ask(name), robot))
        def choose(obj, group, number):
            return self.select(group, number)
        def guarded(obj, tool, kwargs, build):
            if self.active is not None:
                self.refuse('blocked', tool)
            return self.motion(tool, kwargs, build)
        robot.choose = MethodType(choose, robot)
        robot._stateful = MethodType(guarded, robot)
        execute = toolkit.execute_tool
        def feedback(name, arguments):
            item = execute(name, arguments)
            if self.active is not None and name == 'python':
                a = self.active
                item.result = {'object_review':self.note(), **item.result}
                if not a['sent']:
                    item.images.append(a['image'])
                    a['sent'] = True
            return item
        toolkit.execute_tool = feedback

    def new_request(self):
        self.request += 1

    def note(self):
        a = self.active
        return (f"Paused {a['tool']}({a['text']!r}) on {a['camera']}. No later commands ran. "
                f"Compare the numbered scene and crops. In a new reply call obj = robo.choose({a['id']}, n) "
                f"with n from 1 to {len(a['hits'])}. It returns the original {a['tool']} result for that "
                "object. Use the returned object when resuming the plan. Choose 0 to discard the list "
                "and inspect or localize again. A crop number is not evidence of identity.")

    def refuse(self, reason, tool):
        self.events.append(dict(event=reason, tool=tool, group=self.active['id'], request=self.request))
        raise ReviewRequired(self.note())

    def measure(self, key, hit, frame):
        tool, text, camera, level = key
        primitives = self.native._primitives
        previous = primitives.sam3_client
        temporary = KnownHit(previous, hit, frame, text)
        try:
            primitives.sam3_client = temporary
            result = self.original[tool](text, camera, level)
            if not temporary.used:
                raise RuntimeError('detection not consumed')
            return result
        finally:
            primitives.sam3_client = previous

    def query(self, name, text, camera, threshold):
        if self.active is not None:
            self.refuse('waiting', name)
        text, level = str(text), float(threshold)
        if not text.strip() or not 0 <= level <= 1 or camera not in self.toolkit.robo.CAMERAS:
            return self.original[name](text, camera, level)
        frame = self.channel.get_obs()['vision'][camera]['color']
        candidates = self.sam.segment_many(frame, text_prompt=text, min_score=level)
        hits = usable(candidates, frame.shape[:2])
        key = name, text, camera, level
        if len(hits) <= 1:
            return self.original[name](text, camera, level)
        self.serial += 1
        payload, boxes = sheet(frame, hits)
        step = self.channel.get_status()['step']
        self.active = dict(id=self.serial, created=self.request, hits=hits, frame=frame.copy(), step=step,
                           tool=name, text=text, camera=camera, key=key, image=payload, sent=False)
        self.events.append(dict(event='card', group=self.serial, request=self.request, tool=name, view=camera,
                                step=step, boxes=boxes, digest=hashlib.sha256(payload).hexdigest()))
        raise ReviewRequired(self.note())

    def select(self, group, number):
        a = self.active
        if a is None or type(group) is not int or group != a['id']:
            raise ValueError('no current list with that number')
        if not a['sent'] or self.request <= a['created']:
            self.refuse('premature','choose')
        if type(number) is not int or not 0 <= number <= len(a['hits']):
            raise ValueError('use one of the displayed numbers or 0')
        if self.channel.get_status()['step'] != a['step']:
            self.active = None
            raise ValueError('expired list')
        answer = None if number == 0 else self.measure(a['key'], a['hits'][number-1], a['frame'])
        self.events.append(dict(event='choice', group=group, number=number, request=self.request))
        self.active = None
        return answer

