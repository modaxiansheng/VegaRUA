"""A single instruction-conditioned controller with camera-only object assignment."""
from fold_text import fold,route
import pro_basket,pro_kitchen,pro_spatial,pro_sequence,oven39
def execute(r,language,views,table):
    text=fold(language)
    skill=route(text)
    if skill=='basket':
        result=pro_basket.run(r,language,views,table)
    elif skill=='kitchen':
        result=pro_kitchen.execute(r,text,views)
    elif skill=='spatial':
        result=pro_spatial.solve(r,text,views)
    elif skill=='microwave':
        result=oven39.execute(r,text,views)
    else:
        result=pro_sequence.execute(r,text,views)
    if (skill=='basket' or 'book' in text) and not r.state().truncated:
        pose=r.state().arm('right')
        if pose.gripper>.92:
            raised=r.move_to([*pose.tcp_pos[:2],max(1.065,pose.tcp_pos[2]+.066)],arm='right',gripper=r.OPEN,path='line')
            if raised.reached and not raised.truncated:
                moved=r.move_to([0.,-.03,1.075],arm='right',gripper=r.OPEN,pitch=90.,roll=0.,yaw=0.,path='auto')
                result['away']=bool(moved.reached)
    return dict(text=text,skill=skill,details=result)
