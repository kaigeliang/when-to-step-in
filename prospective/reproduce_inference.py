"""Portable entry point for a fresh run; use a separate copy to preserve published timings."""
from pathlib import Path
import argparse, shutil,sys
HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke',action='store_true',help='Stop after one complete trace; no cohort completion marker is written.')
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--media',type=Path,required=True)
    args=p.parse_args(); out=args.out.resolve()
    if out.exists() and any(out.iterdir()):p.error('choose an empty output directory')
    if not args.model.is_dir() or not args.media.is_dir():p.error('missing model or media directory')
    out.mkdir(exist_ok=True,parents=True)
    for name in ('protocol.json','selection_lock.json','selection_lock.sha256','service_completion_amendment.json','run_timed.py','frames.py','make_packet.py','RUN_REVIEW.md'):
        shutil.copy2(HERE/name,out/name)
    (out/'private').mkdir();(out/'private/model').symlink_to(args.model.resolve(),target_is_directory=True);(out/'private/media').symlink_to(args.media.resolve(),target_is_directory=True)
    sys.path.insert(0,str(out))
    import run_timed
    run_timed.ROOT=HERE/'sources'
    if args.smoke:
        prepare=run_timed.prepare_video
        def first_trace(rows):
            prepare(rows)
            print('Portable smoke completed one timed trace',flush=True)
            raise SystemExit(0)
        run_timed.prepare_video=first_trace
    run_timed.main()
if __name__=='__main__':main()
