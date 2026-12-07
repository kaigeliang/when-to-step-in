"""Generate the expansion's TeX tables and a concise data summary from locked tables."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SOURCES=("HoloAssist","gtea","breakfast")
DISPLAY={"HoloAssist":"HoloAssist","gtea":"GTEA","breakfast":"Breakfast"}
ARMS=(("send_all","No check"),("ttl","Eight-second TTL"),("motion","Frame motion"),
      ("trigger_direct","Qwen, trigger"),("latest_direct","Qwen, latest"),("smolvlm2_latest","SmolVLM2, latest"))


def read(path):return json.loads(path.read_text())


def tex_ci(value):
    return f"{100*value['point']:.1f}\\% ({100*value['ci95'][0]:.1f}--{100*value['ci95'][1]:.1f}\\%)" if value["point"] is not None else "undefined"


def interval_delta(item):
    lo,hi=item["ci95"]
    return f"{100*item['point']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"


def four(c):
    return "/".join(str(c.get(x,0)) for x in ("VALID","INVALID","UNKNOWN","DISPUTED"))


def main():
    outcome=read(ROOT/"results.json");eligible=read(ROOT/"eligibility.json");audit=read(ROOT/"audit_reference_results.json")
    allr=outcome["all"];ego=outcome["egocentric"];ext=outcome["breakfast"]
    with (ROOT/"reference.csv").open() as f:refs=list(csv.DictReader(f))
    proposals=[read(path) for path in sorted((ROOT/"proposals").glob("*.json"))]
    proposal_prompts=len({(p["task"],tuple(p["options"])) for p in proposals})
    check_prompts=len({(p["task"],p["candidate"]) for p in proposals})
    vt=len({(r["source"],r["video_id"],r["candidate"]) for r in refs});cells=[]
    for s in SOURCES:
        z=outcome[s];agree=z["agree_unique_cards"]
        cells.append(f"{DISPLAY[s]} & {z['n_videos']} & {z['n_candidates']} & {z['anchor_states'].get('VALID',0)} & "
                     f"{z['expiry4']['numerator']} & {z['expiry12']['numerator']} & {100*agree[0]/agree[1]:.1f}"+r"\\")
    text=r"""\begin{table}[!ht]
\centering\small
\caption{Independent expansion. The two expiry columns count originally valid candidates that both reviewers judged invalid at the scheduled display. Agreement is the percentage of unique cards on which the two assigned reviewers chose the same one of three labels. Breakfast is the external third-person transfer.}
\label{tab:large-expiry}
\begin{tabular}{lrrrrrr}
\toprule
Source & Videos & Proposals & Valid anchors & Invalid at 4 s & Invalid at 12 s & Agree (\%)\\
\midrule
"""+'\n'.join(cells)+r"""
\bottomrule
\end{tabular}
\end{table}
"""
    text+=f"The {proposal_prompts} task-menu prompts produced {allr['n_unique_candidate_texts']} distinct instruction strings, {check_prompts} task--instruction prompts for the verifier and {vt} video--instruction combinations. "
    text+=f"After merging identical text-and-frame observations, {eligible['unique_cards']:,} unique cards account for {eligible['endpoints']:,} endpoints. "
    text+=f"Among the {ego['expiry12']['denominator']} initially valid egocentric reminders, {ego['expiry4']['numerator']} were invalid at four seconds and {ego['expiry12']['numerator']} at twelve. "
    text+=f"The twelve-second fraction was {tex_ci(ego['expiry12'])} under source-stratified video resampling. "
    text+=f"The paired change from four to twelve seconds was {interval_delta(ego['expiry_12_minus_4'])} percentage points (95\\% interval). "
    text+=f"On the third-person transfer it was {ext['expiry12']['numerator']}/{ext['expiry12']['denominator']} ({tex_ci(ext['expiry12'])}). "
    text+=f"The initial valid anchors came from {ego['n_valid_anchor_clusters']} egocentric and {ext['n_valid_anchor_clusters']} third-person recordings. "
    a=audit["counts"]["all"]
    text+=f"An additional masked reviewer agreed on {a.get('matches_primary_known',0)}/{a.get('primary_known',0)} jointly valid or invalid items within a label-independent, 60-recording audit.\n"
    text+=r"""\begin{table}[!ht]
\centering\small
\caption{Delivery on common deadlines. Entries are valid / invalid / unknown / disputed sends. The final columns count timed-out decisions. Different policies receive the same candidate and must finish by the same scheduled display.}
\label{tab:large-delivery}
\begin{tabular}{lrrrr}
\toprule
Policy & Egocentric sends & Third-person sends & Ego timeouts & Transfer timeouts\\
\midrule
"""
    for key,name in ARMS:
        a=ego["policies"][key]["counts"];b=ext["policies"][key]["counts"]
        text+=f"{name} & {four(a)} & {four(b)} & {a.get('timeout',0)} & {b.get('timeout',0)}"+r"\\"+"\n"
    text+=r"""\bottomrule
\end{tabular}
\end{table}
"""
    text+=f"Across {ego['n_opportunities']:,} egocentric opportunities, switching the Qwen verifier from trigger to latest evidence changed valid sends by {interval_delta(ego['paired_latest_minus_trigger']['valid_delta_per_opportunity'])} per 100 and invalid sends by {interval_delta(ego['paired_latest_minus_trigger']['invalid_delta_per_opportunity'])} (paired 95\\% intervals). "
    text+=f"Using SmolVLM2 on the same latest images changed valid sends relative to Qwen by {interval_delta(ego['paired_smol_minus_qwen_latest']['valid_delta_per_opportunity'])} per 100 and invalid sends by {interval_delta(ego['paired_smol_minus_qwen_latest']['invalid_delta_per_opportunity'])}. "
    text+="These are end-to-end decisions at the recorded device speed. The tables distinguish timeouts and abstention.\n"
    if (ROOT.parent/"paper").is_dir():
        (ROOT.parent/"paper/expanded_tables.tex").write_text(text)
    lines=["# When to Step In and When to Withhold","", "## Expanded held-out results","",
           f"{allr['n_videos']} eligible source recordings, {allr['n_candidates']} candidate occurrences, {vt} video–instruction combinations, "
           f"{allr['n_unique_candidate_texts']} distinct instructions and {allr['n_opportunities']:,} scheduled opportunities. "
           f"{proposal_prompts} task-menu prompts yielded {check_prompts} distinct task–instruction prompts for the gate. {eligible['unique_cards']:,} unique visual evidence cards each received two judgments. The original ten-video pilot has a separate reference.","",
           "| Source | Recordings | Candidate occurrences | Distinct instructions | Initially valid | Invalid at 4 s | Invalid at 12 s | Agreement |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in SOURCES:
        z=outcome[s];a,b=z["agree_unique_cards"];lines.append(f"| {DISPLAY[s]} | {z['n_videos']} | {z['n_candidates']} | {z['n_unique_candidate_texts']} | {z['expiry4']['denominator']} | {z['expiry4']['numerator']} | {z['expiry12']['numerator']} | {a}/{b} |")
    lines+=["","Counts in the last two timing columns follow exactly the same initially valid reminders. Joint UNKNOWN and disagreements stay in the original denominator. The JSON gives clustered intervals and separate comparisons by clock and perspective.","",
            "| Gate | First person V/I/U/disputed | Third person V/I/U/disputed | First person timeouts | Third person timeouts |","|---|---:|---:|---:|---:|"]
    for k,n in ARMS:
        a=ego["policies"][k]["counts"];b=ext["policies"][k]["counts"]
        lines.append(f"| {n} | {four(a)} | {four(b)} | {a.get('timeout',0)} | {b.get('timeout',0)} |")
    grouped={}
    for row in refs:
        grouped.setdefault(row["candidate_id"],{})[row["clock"]]=row
    examples=[]
    for source in SOURCES:
        for ident,rows in sorted(grouped.items()):
            states=[rows[h]["reference"] for h in ("trigger","4","12")]
            if rows["trigger"]["source"]==source and states==["VALID","VALID","INVALID"]:
                example=rows["trigger"];t=example["trigger_s"]
                examples.append(f"| {DISPLAY[source]} | {example['candidate']} | {float(t):.2f} s | [Source and evidence ledger](proposals/{ident}.json) |")
                break
    if examples:
        lines += ["","### Following one reminder through time","",
                  "In each example both reviewers judged the instruction actionable at the trigger and four seconds later, then invalid at twelve seconds. "
                  "We show the first qualifying candidate per source in identifier order. Each ledger supplies the three original frame windows.","",
                  "| Source | Exact reminder | Trigger time | Recording |","|---|---|---:|---|",*examples]
    counts=audit["counts"]["all"]
    matrix=audit["matrix_primary_vs_auditor"]["all"]
    unknown=sum(v for k,v in matrix.items() if k.startswith("UNKNOWN|"))
    lines += ["", "### Independent third-reader cross-check", "",
              f"An additional masked reader examined one item from each of 60 recordings, balanced across the three sources. "
              f"They matched the primary pair on {counts.get('matches_primary_known',0)}/{counts.get('primary_known',0)} jointly valid or invalid items "
              f"and retained UNKNOWN on {matrix.get('UNKNOWN|UNKNOWN',0)}/{unknown} jointly unresolved items. "
              f"On {counts.get('primary_disputed',0)} originally disputed items they agreed with one of the two votes on {counts.get('matches_one_of_split',0)}."]
    lines+=["","The primary gold measures visible applicability under a source-specific recorded clock. The independent 60-item cross-check is summarized in [audit_reference_results.json](audit_reference_results.json). [Full numerical results](results.json) · [Scoring and reproduction](README.md)"]
    (ROOT/"RESULTS.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":main()
