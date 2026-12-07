"""CPU-only source-PTS indexing and causal frame extraction for display-time review.

Full sequential decoding avoids nominal seek timestamps. showinfo emits integer
PTS and the filter time base; a second pass verifies the selected decoded PTS.
References: https://ffmpeg.org/ffmpeg-filters.html#showinfo and
https://ffmpeg.org/ffmpeg.html (copyts, fps_mode).
"""
import bisect
import hashlib
import json
import re
import subprocess
from fractions import Fraction
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def ffmpeg_path():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def base_command(video):
    return [ffmpeg_path(), '-nostdin', '-hide_banner', '-nostats', '-loglevel', 'info',
            '-copyts', '-hwaccel', 'none', '-threads', '1', '-i', str(video),
            '-map', '0:v:0', '-an', '-sn', '-dn', '-filter_threads', '1']


def parse_showinfo(log):
    bases = re.findall(r'config in time_base:\s*(\d+/\d+)', log)
    assert bases and len(set(bases)) == 1, 'Missing/changing decoded time base'
    frames = []
    for line in log.splitlines():
        if 'showinfo' not in line:
            continue
        m = re.search(r'\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:', line)
        if m:
            duration = re.search(r'\bduration:\s*(\d+)', line)
            frames.append({'n': int(m[1]), 'pts': int(m[2]),
                           'duration_pts': int(duration[1]) if duration else None})
    assert frames and [f['n'] for f in frames] == list(range(len(frames)))
    return bases[0], frames


def index_video(video, output, expected_sha256):
    video, output = Path(video), Path(output)
    assert sha(video) == expected_sha256, 'Source video hash mismatch'
    if output.exists():
        result = json.loads(output.read_text())
        assert result['source_sha256'] == expected_sha256
        assert result['index_script_sha256'] == sha(Path(__file__))
        return result
    command = base_command(video) + ['-vf', 'showinfo=checksum=0',
                                    '-fps_mode', 'passthrough', '-f', 'null', '-']
    process = subprocess.run(command, capture_output=True, text=True)
    log = output.with_suffix('.decode.log')
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(process.stderr)
    assert process.returncode == 0, f'Decode failed; see {log}'
    time_base, frames = parse_showinfo(process.stderr)
    # Existing replay timestamps are zero-based. Refuse an uncalibrated nonzero
    # source origin rather than quietly claiming its PTS matches that timeline.
    assert frames[0]['pts'] == 0, 'Nonzero source origin needs explicit calibration'
    assert all(b['pts'] > a['pts'] for a, b in zip(frames, frames[1:])), 'Nonmonotonic source PTS'
    assert frames[-1]['duration_pts'] and frames[-1]['duration_pts'] > 0
    result = {'source_sha256': expected_sha256, 'time_base': time_base,
              'index_script_sha256': sha(Path(__file__)),
              'ffmpeg_version': subprocess.check_output([ffmpeg_path(), '-version'], text=True).splitlines()[0],
              'command': command, 'decode_log_sha256': sha(log), 'frames': frames,
              'end_pts_exclusive': frames[-1]['pts'] + frames[-1]['duration_pts']}
    dump(output, result)
    return result


def frame_at_or_before(index, requested_s):
    requested = Fraction(str(requested_s))
    assert requested >= 0
    time_base = Fraction(index['time_base'])
    if requested >= index['end_pts_exclusive'] * time_base:
        return {'status': 'BEYOND_VIDEO_END', 'requested_s': float(requested),
                'end_s_exclusive': float(index['end_pts_exclusive'] * time_base)}
    pts_values = [r['pts'] for r in index['frames']]
    n = bisect.bisect_right(pts_values, requested / time_base) - 1
    assert n >= 0
    frame = index['frames'][n]
    actual = frame['pts'] * time_base
    assert actual <= requested
    if n + 1 < len(pts_values):
        assert requested < pts_values[n + 1] * time_base
    return {'status': 'OK', 'requested_s': float(requested), 'frame_n': n,
            'pts': frame['pts'], 'time_base': index['time_base'],
            'actual_pts_s': float(actual), 'quantization_s': float(requested - actual)}


def extract_frames(video, index, frame_numbers, directory):
    """One sequential pass; verify the exact PTS of every selected output JPEG."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    numbers = sorted(set(frame_numbers))
    assert numbers and all(0 <= n < len(index['frames']) for n in numbers)
    receipt = directory / 'EXTRACTION.json'
    identity = {'source_sha256': index['source_sha256'], 'frame_numbers': numbers,
                'index_script_sha256': sha(Path(__file__))}
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        assert saved['identity'] == identity
        assert all(sha(directory / r['filename']) == r['sha256'] for r in saved['outputs'])
        return {r['frame_n']: r for r in saved['outputs']}
    # A failed attempt may leave only this function's numbered partial JPEGs.
    for p in directory.glob('[0-9][0-9][0-9][0-9][0-9][0-9].jpg'):
        p.unlink()
    expression = '+'.join(f'eq(n\\,{n})' for n in numbers)
    filters = f"select='{expression}',scale=640:-2,showinfo=checksum=0"
    command = base_command(video) + ['-vf', filters, '-fps_mode', 'passthrough',
                                    '-threads', '1', '-q:v', '2', str(directory / '%06d.jpg')]
    process = subprocess.run(command, capture_output=True, text=True)
    (directory / 'extract.log').write_text(process.stderr)
    assert process.returncode == 0, 'Frame extraction failed; inspect extract.log'
    time_base, selected = parse_showinfo(process.stderr)
    assert time_base == index['time_base'] and len(selected) == len(numbers)
    images = sorted(directory.glob('[0-9][0-9][0-9][0-9][0-9][0-9].jpg'))
    assert len(images) == len(numbers)
    outputs = []
    for n, decoded, image in zip(numbers, selected, images):
        assert decoded['pts'] == index['frames'][n]['pts'], 'Extracted PTS differs from indexed source PTS'
        outputs.append({'frame_n': n, 'pts': decoded['pts'], 'time_base': time_base,
                        'filename': image.name, 'sha256': sha(image)})
    dump(receipt, {'identity': identity, 'outputs': outputs, 'command': command,
                   'log_sha256': sha(directory / 'extract.log')})
    return {r['frame_n']: r for r in outputs}
