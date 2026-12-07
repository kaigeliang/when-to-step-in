"""Select source PTS causally on a 5 Hz observation grid; no annotation data."""
from fractions import Fraction
from pathlib import Path
import json, math
import av
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def read_json(p):
    return json.loads(p.read_text())
def save_json(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(p)
def ticks(clock):
    """Four chronological observation grid indices, relative to first presented frame."""
    return [math.floor((clock - back)*5+1e-7) for back in (3,2,1,0)]
class Source:
    def __init__(self,vid):
        self.video=vid
        self.container=av.open(str(HERE/'private/media'/f'{vid}.mp4'))
        self.stream=self.container.streams.video[0]
        self.start=self.stream.start_time or 0
        self.tb=self.stream.time_base
        self.duration=(float(self.stream.duration*self.tb) if self.stream.duration else self.container.duration/1e6)
        self.cache={}
    def get(self,n):
        if n in self.cache: return self.cache[n]
        target=Fraction(n,5)
        assert target>=0
        seek=max(self.start,math.floor(target/self.tb)+self.start)
        self.container.seek(seek,stream=self.stream,any_frame=False,backward=True)
        best=None
        for v in self.container.decode(self.stream):
            if v.pts is None: continue
            pts=(v.pts-self.start)*v.time_base
            if pts>target: break
            best=v
        if best is None: raise ValueError(f'Missing causal frame {self.video}@{target}')
        pts=(best.pts-self.start)*best.time_base
        assert 0<=target-pts < Fraction(1,2),(self.video,pts,target)
        image=best.to_image().convert('RGB')
        image.thumbnail((640,480),Image.Resampling.LANCZOS)
        f=HERE/'private/frames'/self.video/f'{n}.jpg';f.parent.mkdir(exist_ok=True,parents=True)
        image.save(f,quality=91)
        meta={'tick':n,'request_s':float(target),'source_pts':best.pts,'time_base':str(best.time_base),'start_pts':self.start,'relative_pts_s':float(pts),'path':str(f.relative_to(HERE))}
        self.cache[n]=meta
        return meta
    def sample(self,clock):
        frames=[self.get(n) for n in ticks(clock)]
        assert all(f['relative_pts_s']<=f['request_s']<=clock+1e-6 for f in frames)
        return frames
    def close(self):self.container.close()
def load_images(frames,max_side=448):
    ims=[]
    for f in frames:
        with Image.open(HERE/f['path']) as im:
            im=im.convert('RGB');im.thumbnail((max_side,max_side),Image.Resampling.LANCZOS);ims.append(im)
    return ims
