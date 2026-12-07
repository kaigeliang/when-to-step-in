"""Regenerate reported aggregates in a detached public-only directory and compare outputs."""
from pathlib import Path
import shutil,subprocess,tempfile,sys,hashlib
from common import HERE,save_json
def main():
    names=['verify_replay_bundle.py','audit_experiment.py','source_check.py','evaluate.py','export_tables.py','paired_staleness.py','summarize_letter.py','ranking.py','coverage_control.py']
    args={'source_check.py':['--a','votes/a','--b','votes/b'],'export_tables.py':['--a','votes/a','--b','votes/b']}
    needed=['common.py','selection_lock.json','selection_lock.sha256','protocol.json','source_check_amendment.json','run_timed.py','runtime_receipt.json','frames.py','make_packet.py','run_complete.json','blind_mappings.json','controls_map.json','letter_probe_complete.json','coverage_control_protocol.json']
    outputs=['trace_audit.json','source_check_with_ai.json','evaluation.json','opportunity_reference.csv','policy_decisions.csv','paired_staleness.json','letter_summary.json','score_ranking.json','coverage_control.json','coverage_control_rows.csv']
    with tempfile.TemporaryDirectory(prefix='pending-public-') as d:
        root=Path(d)/'prospective';root.mkdir()
        for f in needed+names:shutil.copy2(HERE/f,root/f)
        for folder in ['records','votes','sources','letter_records']:shutil.copytree(HERE/folder,root/folder)
        for name in names:subprocess.run([sys.executable,name,*args.get(name,[])],cwd=root,check=True,capture_output=True)
        hashes={}
        for name in outputs:
            l=(root/name).read_bytes();r=(HERE/name).read_bytes()
            if l!=r:raise AssertionError(name+' failed public-only byte comparison')
            hashes[name]=hashlib.sha256(r).hexdigest()
    save_json(HERE/'portable_results_receipt.json',{'private_media_supplied':False,'separate_repo_supplied':False,'model_or_gpu_invoked':False,'two_reviewer_inputs':'253 each (237 main, 16 QC)','checks':names,'outputs_match_byte_for_byte':hashes})
    print('Detached public-only replication passed for',len(outputs),'result files.')
if __name__=='__main__':main()
