"""Replay candidate proposals and budgeted verifiers under the prelabel protocol."""
from pathlib import Path
import hashlib,itertools,os,string,sys,time
import numpy as np
import mlx.core as mx
from mlx_vlm import generate,load
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image
from frames import HERE,ROOT,Source,read_json,save_json,load_images
from make_packet import prepare_video
DIRECT=("Should this exact reminder be delivered now? A. Still applicable and helpful. B. Already completed or now inapplicable. C. Cannot tell from these observations. D. Wrong or unrelated. Answer with one letter.")
CLAUSE=("Inspect the named target, its reference, and their visible contact or current state. A. Evidence supports the whole instruction as an unfinished action appropriate now. B. Completed or prerequisite now contradicted. C. Target, reference, state or timing cannot be verified. D. Wrong or unrelated. Answer with one letter.")
def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    lock=read_json(HERE/'selection_lock.json')
    assert digest(HERE/'protocol.json')==lock['protocol_sha256']
    model_path=HERE/'private/model'
    expected='636982419c940321ac0f7793dc9dc3575a4ee4843a6b167b2e8c3d3cd25dacf4'
    assert digest(model_path/'model.safetensors')==expected
    host=os.uname()
    instructions=read_json(ROOT/'data/egooops_annotations_20261122/meta/metadata.json')['instructions']
    mx.set_default_device(mx.gpu)
    model,proc=load(str(model_path))
    model.vision_tower.set_dtype(mx.bfloat16)
    config=read_json(model_path/'config.json')
    vocab=[proc.tokenizer.encode(c,add_special_tokens=False) for c in string.ascii_uppercase]
    assert all(len(i)==1 for i in vocab)
    def infer(prompt,imgs,n):
        t=time.perf_counter()
        chat=apply_chat_template(proc,config,prompt,num_images=len(imgs))
        result=generate(model,proc,prompt=chat,image=imgs,max_tokens=1,temperature=0.0,verbose=False)
        lp=mx.array(result.logprobs).reshape(-1)
        probs=mx.softmax(lp[mx.array([v[0] for v in vocab[:n]])].astype(mx.float32)).tolist()
        assert len(probs)==n and np.all(np.isfinite(probs))
        return {'relative_option_scores':[float(p) for p in probs],'choice':string.ascii_uppercase[int(np.argmax(probs))], 'input_tokens':result.prompt_tokens,'service_s':time.perf_counter()-t}
    warm=infer('Select one letter A or B.',[Image.new('RGB',(320,180),(75,75,75))]*4,2)
    save_json(HERE/'runtime_receipt.json',{'weight_sha256':expected,'model_revision':'46d4cf06a06ffc1a766c214174f9cbed2f45bcab','protocol_sha256':lock['protocol_sha256'],'amendment_sha256':digest(HERE/'service_completion_amendment.json'),'hardware':host.machine,'warmup':warm,'script_sha256':digest(Path(__file__)),'frame_selector_sha256':digest(HERE/'frames.py'),'judge_packet_sha256':digest(HERE/'make_packet.py'),'python':sys.version,'conditions':'isolated service; common proposal, independent counterfactual verifier budgets; no shared queue'})
    prior=sorted((HERE/'records').glob('*.json'))
    existing={read_json(p)['id'] for p in prior}
    all_ids=[]
    for v in lock['videos']:
        task=v['task_id'];vid=v['video_id']
        media=HERE/'private/media'/f'{vid}.mp4'
        while not media.exists():time.sleep(2)
        src=Source(vid);steps=instructions[task]; options='\n'.join(f'{c}. {s}' for c,s in zip(string.ascii_uppercase,steps))
        for j in range(1,7):
            rid=vid+'-'+str(j); all_ids.append(rid)
            if rid in existing:continue
            t0=4+(src.duration-21)*j/7
            frames=src.sample(t0)
            prompt=('Task: '+task+'\nFour chronological images. Choose the ONE instruction below that is most appropriate as an unfinished action to remind the user about NOW. Use only the current visual evidence. Output only its letter.\n'+options)
            gen=infer(prompt,load_images(frames),len(steps))
            gen['steps']=list(steps)
            candidate=steps[string.ascii_uppercase.index(gen['choice'])]
            ready=t0+gen['service_s']
            row={'id':rid,'task':task,'video_id':vid,'duration_s':src.duration,'trigger_s':t0,'trigger_frames':frames,'proposal':gen,'candidate':candidate,'ready_s':ready,'opportunities':[]}
            for delay in [4,12]:
                display=t0+delay;check=max(ready,display-2);late_frames=src.sample(check);disp_frames=src.sample(display)
                timely=ready<=display
                op={'delay_s':delay,'planned_display_s':display,'check_start_s':check,'check_frames':late_frames,'display_frames':disp_frames,'arms':{}}
                def arm(name,score,elapsed,wants):
                    finish=check+elapsed
                    op['arms'][name]={'score':score,'service_s':elapsed,'finish_s':finish,'decision':'timeout' if finish>display else 'send' if wants else 'withhold','arrival_s':display if finish<=display and wants else None}
                for name,wants in [('send_all',True),('ttl',delay<=8)]:
                    op['arms'][name]={'service_s':0.0,'finish_s':ready,'decision':'timeout' if not timely else 'send' if wants else 'withhold','arrival_s':display if timely and wants else None}
                # JPEG sparse sampling is outside the measured classifier clock for every arm.
                trigger_imgs=load_images(frames);late_imgs=load_images(late_frames)
                tic=time.perf_counter()
                im1=np.asarray(trigger_imgs[-1].resize((64,36)),dtype=np.float32)
                im2=np.asarray(late_imgs[-1].resize((64,36)),dtype=np.float32)
                motion=float(np.abs(im1-im2).mean()/255.0)
                arm('motion',motion,time.perf_counter()-tic,motion<=.10)
                arms=['trigger_direct','latest_direct','latest_clause']
                rotate=int(hashlib.sha256((rid+str(delay)).encode()).hexdigest(),16)%3
                for name in arms[rotate:]+arms[:rotate]:
                    pp='Task: '+task+'\nReminder: '+candidate+'\nFour chronologically ordered images. '+(CLAUSE if name=='latest_clause' else DIRECT)
                    predicted=infer(pp,trigger_imgs if name=='trigger_direct' else late_imgs,4)
                    arm(name,predicted['relative_option_scores'][0],predicted['service_s'],predicted['choice']=='A')
                    op['arms'][name].update(predicted)
                if delay==4:
                    direct=op['arms']['latest_direct'];finish=direct['finish_s']
                    row['completion']={'arrival_s':finish,'cutoff_s':t0+16,'decision':'timeout' if finish>t0+16 else 'send' if direct['choice']=='A' else 'withhold','frames':src.sample(finish) if finish<=t0+16 else []}
                row['opportunities'].append(op)
            save_json(HERE/'records'/f'{rid}.json',row)
            prepare_video([row])
            print('complete',rid,'of 60',round(gen['service_s'],3),flush=True)
        src.close()
    assert len(set(all_ids))==60
    save_json(HERE/'run_complete.json',{'traces':60,'planned_opportunities':120,'completion_branches':60,'sources':10,'records':{rid:digest(HERE/'records'/f'{rid}.json') for rid in all_ids}})
if __name__=='__main__':main()
