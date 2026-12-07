"""Release compact blind-ID joins without any private images or service secrets."""
from common import HERE,read_json,save_json
def main():
    assert (HERE/'run_complete.json').exists()
    mapping={k:[read_json(p) for p in sorted((HERE/'private/coordinator'/k).glob('*.json'))] for k in ('a','b')}
    keys=[{key for r in mapping[v] for key in r['keys']} for v in mapping]
    assert len(keys[0])>=180 and keys[0]==keys[1]
    save_json(HERE/'blind_mappings.json',mapping)
if __name__=='__main__':main()
