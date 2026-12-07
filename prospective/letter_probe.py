"""Post hoc matched-image and null-image experiment with counterbalanced option letters."""
from pathlib import Path
from collections import Counter
import hashlib,itertools,json,os,string,time
import numpy as np
import mlx.core as mx
from mlx_vlm import load,generate
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image
from frames import HERE,load_images,read_json,save_json
from run_timed import DIRECT
LETTERS='ABCD'
SEMANTICS=['VALID','INVALID','UNKNOWN','UNRELATED']
DESCRIPTIONS=read_json(HERE/'letter_probe_protocol.json')['semantics']
def h(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def wording(order):
    return 'Should this exact reminder be delivered now? '+' '.join(f'{letter}. {DESCRIPTIONS[q]}' for letter,q in zip(LETTERS,order))+' Answer with one letter.'
def main():
    protocol=read_json(HERE/'letter_probe_protocol.json');ledger=read_json(HERE/'run_complete.json')
    assert h(HERE/'run_complete.json')==protocol['primary_record_ledger']
    assert h(HERE/'private/model/model.safetensors')==read_json(HERE/'runtime_receipt.json')['weight_sha256']
    assert wording(range(4))==DIRECT
    mx.set_default_device(mx.gpu)
    model_dir=HERE/'private/model';model,proc=load(str(model_dir));model.vision_tower.set_dtype(mx.bfloat16);config=read_json(model_dir/'config.json')
    ids=[proc.tokenizer.encode(l,add_special_tokens=False) for l in LETTERS];assert all(len(i)==1 for i in ids)
    ids=mx.array([v[0] for v in ids])
    def forward(prompt,imgs):
        tic=time.perf_counter();chat=apply_chat_template(proc,config,prompt,num_images=len(imgs));result=generate(model,proc,prompt=chat,image=imgs,max_tokens=1,temperature=0.0,verbose=False)
        lp=mx.array(result.logprobs).reshape(-1);assert lp.size>1000
        pred=mx.softmax(lp[ids].astype(mx.float32)).tolist();assert np.all(np.isfinite(pred))
        return {'letter_scores':dict(zip(LETTERS,pred)),'raw_choice':LETTERS[int(np.argmax(pred))],'input_tokens':result.prompt_tokens,'service_s':time.perf_counter()-tic}
    warm=forward('Select one letter A or B.',[Image.new('RGB',(320,180),(75,75,75))]*4)
    n=0
    for rid in sorted(ledger['records']):
        orig=HERE/'records'/f'{rid}.json';assert h(orig)==ledger['records'][rid]
        row=read_json(orig)
        for op in row['opportunities']:
            delay=op['delay_s'];uid=f'{rid}_{delay}';dest=HERE/'letter_records'/f'{uid}.json'
            if dest.exists():continue
            prefix=f"Task: {row['task']}\nReminder: {row['candidate']}\nFour chronologically ordered images. "
            fs=op['check_frames'];ims=load_images(fs)
            for f in fs:assert f['relative_pts_s']<=f['request_s']<=op['check_start_s']+1e-7
            def execute(shift,imgs):
                order=[(q+shift)%4 for q in range(4)]
                timing=forward(prefix+wording(order),imgs)
                desc={l:SEMANTICS[i] for l,i in zip(LETTERS,order)}
                return {**timing,'meaning_by_letter':desc,'semantic_choice':desc[timing['raw_choice']],'valid_letter':next(l for l in LETTERS if desc[l]=='VALID'),'semantic_valid_score':next(timing['letter_scores'][l] for l in LETTERS if desc[l]=='VALID')}
            old=op['arms']['latest_direct'];probs=old['relative_option_scores']
            canonical={'letter_scores':dict(zip(LETTERS,probs)),'raw_choice':old['choice'],'input_tokens':old['input_tokens'],'service_s':old['service_s'],'meaning_by_letter':dict(zip(LETTERS,SEMANTICS)),'semantic_choice':SEMANTICS[LETTERS.index(old['choice'])],'valid_letter':'A','semantic_valid_score':probs[0],'execution':'original prospective run'}
            order=sorted([1,2,3],key=lambda step: hashlib.sha256(f'{uid}-{step}'.encode()).digest())
            entries=[canonical]+[execute(shift,ims) for shift in order]
            out={'id':uid,'video_id':row['video_id'],'candidate_id':rid,'delay_s':delay,'check_start_s':op['check_start_s'],'input_pts':[f['source_pts'] for f in fs],'permutation_order':order,'real_image':entries}
            n+=3
            if delay==4:
                out['neutral_image']=execute(0,[Image.new('RGB',im.size,(127,127,127)) for im in ims]);n+=1
                if rid.endswith('-1'):out['canonical_repeat']=execute(0,ims);n+=1
            save_json(dest,out);print('complete',uid,'new_calls_this_execution',n,flush=True)
    files=sorted((HERE/'letter_records').glob('*.json'))
    assert len(files)==120
    save_json(HERE/'letter_probe_complete.json',{'protocol_sha256':h(HERE/'letter_probe_protocol.json'),'run_script_sha256':h(Path(__file__)),'new_model_calls':430,'original_forward_results_reused':120,'warmup':warm,'records':{f.stem:h(f) for f in files}})
if __name__=='__main__':main()
