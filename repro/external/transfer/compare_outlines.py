"""Compare the two live prompt paths for ordinary and switched lists; synthetic RGB only."""
import sys,base64
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import smoke,questions,block_prompt,neutral_prompt,neutral
from PIL import Image
def run():
    rgb,masks,props=smoke.sample()
    encode=lambda img:base64.b64encode(questions.png(Image.fromarray(img))).decode()
    for camera in ['cam_head','head_camera']:
        for arm in ['V0','V1']:
            args=dict(instruction='Stack the two pieces.',rgb=encode(rgb),masks=[encode(k.astype('uint8')*255) for k in masks],
                      mode='stack',placed=0,note='',options=props,turn=0,arm=arm,camera=camera)
            tech={}
            old=block_prompt.messages(args)
            new=neutral_prompt.messages(args,tech)
            assert tech==dict(omitted=0,labels=2)
            def fields(log):
                for msg in log:
                    yield msg['role']
                    if isinstance(msg['content'],str):
                        yield msg['content']
                    else:
                        for item in msg['content']:
                            yield item['type']
                            if item['type']=='text':yield item['text']
            assert list(fields(new))==list(fields(old))
            def images(log):
                return [t['image_url']['url'] for m in log if type(m['content'])==list
                        for t in m['content'] if t['type']=='image_url']
            a,b=images(old),images(new)
            assert len(a)==len(b)==3 and a[0]==b[0]
            assert a[1]!=b[1] and a[2]!=b[2]
    print('The four synthetic prompts have identical roles, instruction, numbers and initial camera image.')
if __name__=='__main__':run()
