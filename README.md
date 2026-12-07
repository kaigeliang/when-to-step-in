<div align="center">

# When to Step In and When to Withhold:<br>Delivery-Time Evaluation and Risk-Controlled Gating for Proactive Egocentric Assistants

**Kaige LIANG\*** · **Yu Hin LIANG\***<br>
HKUST (Guangzhou) · AIAA 3800 Human-Centered Artificial Intelligence (Group 17)<br>
<sub>\*Equal contribution</sub>

[📄 **Paper (PDF)**](paper/main.pdf) · [🎬 **Overview Video**](demos/overview_teaser.mp4) · [🎥 **Recorded Demos**](#video-demos) · [💻 **Code Structure**](#repository-structure) · [⚖️ **Asset Licenses**](ASSETS.md)

<br>

<a href="demos/overview_teaser.mp4"><img src="demos/overview_teaser_poster.png" alt="Project Overview Demo Video (click to play MP4)" width="92%"></a><br>
<sub><b>▶ Project Overview Video (48 s · 1080p · Captioned):</b> Click to watch <a href="demos/overview_teaser.mp4"><code>demos/overview_teaser.mp4</code></a> — why proactive reminders expire in seconds and how delivery-time gating solves it.</sub>

<br><br>

<img src="paper/streaming_timeline.png" alt="Streaming replay of a pending reminder" width="92%"><br>
<sub><b>Delivery-Time Evaluation:</b> Holding candidate text fixed across +4 s and +12 s deadlines as task state crosses completion.</sub>

<br><br>

<img src="paper/geometry_method.png" alt="Geometry-supervised residual checking architecture" width="92%"><br>
<sub><b>Geometry-Supervised Residual Gating:</b> Fusing a frozen VLM relation head with a 9×9 spatial residual head supervised by target, reference, and contact geometry during training.</sub>

</div>

---

## Overview

Proactive visual assistants often generate reminders that are valid when proposed yet obsolete by the time they reach the user. **WhenToStepIn** provides an evaluation framework and multi-source benchmark for measuring **delivery-time validity** rather than static proposal accuracy. By holding each candidate utterance fixed, charging visual verifiers their measured on-device service latency, and evaluating outcomes across explicit display deadlines, our benchmark disentangles physical task expiry, verifier ranking quality, and runtime scheduling delays.

- **149-Recording Multi-Source Benchmark:** 100 egocentric videos (HoloAssist, GTEA) and 49 third-person transfer videos (Breakfast), totaling **894** candidate occurrences and **1,788** delivery opportunities ([`expansion/`](expansion)).
- **Chronological & Human-Reviewed Reference:** Chronological blinded screening followed by **full team human review** of every reference annotation (including all disagreements), with raw votes preserved in the supplementary archive.
- **Cross-Cohort & Action-Timing Studies:** Paired clock replays on P³IBench and EgoOops, geometry/relation verifier reanalyses and occlusion-clearance audits on HoloAssist, a 10-video EgoOops pilot, and queue scheduling across **76,885** physical action segments on EPIC-KITCHENS-100.

---

## Video Demos

Click any preview below to open the corresponding narrated MP4 replay (HoloAssist Nintendo Switch setup, CDLA-Permissive-2.0):

<table>
  <tr>
    <td width="50%" align="center">
      <a href="demos/grounded_demo_delays.mp4"><img src="demos/demo_delays.png" alt="Grounded Demo: +4s vs +12s" width="100%"></a><br>
      <sub><b>(a) Same Utterance at +4 s vs. +12 s</b> (<a href="demos/grounded_demo_delays.mp4">MP4</a>)<br>4 Hz contact heatmap with send at 14 s and withhold at 22 s.</sub>
    </td>
    <td width="50%" align="center">
      <a href="demos/matched_prompt_comparison.mp4"><img src="demos/demo_matched_prompt.png" alt="Matched-Prompt Comparison" width="100%"></a><br>
      <sub><b>(b) Rolling Score vs. P³IBench-Inspired Prompt</b> (<a href="demos/matched_prompt_comparison.mp4">MP4</a>)<br>Risk-controlled cutoffs across three consecutive checkpoints.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="demos/joyai_streaming_comparison.mp4"><img src="demos/demo_joyai_sidebyside.png" alt="Delivery Check vs JoyAI Streaming" width="100%"></a><br>
      <sub><b>(c) Delivery Check vs. JoyAI Streaming</b> (<a href="demos/joyai_streaming_comparison.mp4">MP4</a>)<br>Side-by-side comparison with JoyAI-VL-Interaction replies.</sub>
    </td>
    <td width="50%" align="center">
      <a href="demos/p3ibench_streaming_replies.mp4"><img src="demos/demo_p3ibench_streaming.png" alt="P3IBench Free-Form Streaming Replies" width="100%"></a><br>
      <sub><b>(d) P³IBench Free-Form Streaming Replies</b> (<a href="demos/p3ibench_streaming_replies.mp4">MP4</a>)<br>Qwen3-VL-8B streaming output under queueing and generation latency.</sub>
    </td>
  </tr>
</table>

---

## Key Findings

- **Reminders expire rapidly in real manipulation:** Among 207 initially actionable egocentric reminders, **27.5%** became invalid within 4 s and **39.6%** within 12 s (+12.1 pp, 95% CI 5.0–19.4).
- **Off-the-shelf VLM gates confuse timeouts and volume with selectivity:** A fixed `Qwen2.5-VL-3B` gate endorsed every candidate and changed output only via deadline timeouts; `SmolVLM2-500M` lowered invalid sends (146 vs. 419) only by cutting valid sends (108 vs. 257), with no ranking advantage at matched send volume.
- **Waiting for occlusion clearance rarely helps:** Across 21 HoloAssist cases where a checker reported hand clearance within 3 s (84%), only **1/21 (4.8%)** remained jointly actionable—most steps finished behind the hand before clearance.
- **Simple recency rules approach the physical ceiling:** Across 76,885 EPIC-KITCHENS-100 intervals, only **19.7%** of actions remain open at 4 s, and a lightweight `latest-first` queue captures nearly all scheduling headroom available to a clairvoyant oracle.

---

## Repository Structure

| Directory / File | Paper Section | Contents |
|---|---|---|
| [`paper/main.pdf`](paper/main.pdf) | Full Paper & Appendix | Compiled 16-page report PDF (with Appendices A–D) |
| [`demos/`](demos) | Appendix C | Four narrated MP4 video demos and preview frames (HoloAssist) |
| [`expansion/`](expansion) | Sec. 4.1 | 149-video benchmark runner, policy scorer, and matched-volume analysis scripts |
| [`clocks/`](clocks) | Sec. 4.2 | Paired fixed vs. FIFO queue replay analysis on P³IBench and EgoOops |
| [`holo/`](holo) | Sec. 4.3 | Reanalysis scripts for learned 8B relation & 3B geometry verifiers on HoloAssist |
| [`defer/`](defer) | Sec. 4.4 | Occlusion-clearance audit preparation and analysis scripts |
| [`intervals/`](intervals) | Sec. 4.5 | EPIC-KITCHENS-100 action survival curves and queue simulator |
| [`prospective/`](prospective) | Appendix B | 10-video EgoOops pilot, option-order & threshold-transfer control scripts |
| [`judgments/`](judgments) | Appendix A & B | Vote merging, chronological wave diagnostics, and adjudication scripts |

---

## Running the Code

All analysis and queue-simulation scripts run on CPU using Python (tested with Python 3.14 and NumPy 2.4.6):

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy==2.4.6
# Place the benchmark data directories from the supplementary archive into this folder, then run:
.venv/bin/python reproduce.py --epic-cache ./epic-cache --download
```

> **Note:** This public repository hosts the pure implementation code, report PDF, and recorded video demos. Complete tabular benchmark records for end-to-end reproduction are bundled in the accompanying supplementary archive.

---

## Citation & Terms

```bibtex
@misc{liang2026whentostepin,
  title  = {When to Step In and When to Withhold: Delivery-Time Evaluation and Risk-Controlled Gating for Proactive Egocentric Assistants},
  author = {Liang, Kaige and Liang, Yu Hin},
  year   = {2026},
  note   = {AIAA 3800 Project Report, HKUST (Guangzhou)},
  url    = {https://github.com/kaigeliang/when-to-step-in}
}
```

Source datasets and model checkpoints remain governed by their respective licenses; see [`ASSETS.md`](ASSETS.md) for full provenance and attribution.
