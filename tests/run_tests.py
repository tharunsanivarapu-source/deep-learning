import io, json, platform, statistics, sys, time
from pathlib import Path
import numpy as np
import torch
APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / 'tests'))
torch.set_num_threads(1)
import app as flask_app
import notebook_reference as nb
client = flask_app.app.test_client()
LOGS = APP / 'logs'
LOGS.mkdir(exist_ok=True)
DATA = APP / 'tests' / 'data'

def post_text(text):
    return client.post('/predict', json={'text': text})
summary = [f'Environment: Python {platform.python_version()}, torch {torch.__version__}, {platform.machine()}, torch threads = {torch.get_num_threads()}', '']
nt = json.load(open(DATA / 'notebook_traces.json'))['blocks']
traces = {b: v['events'] for b, v in nt.items()}
ref = nb.lstm_block_scores(traces, nb.load_model())
rows = []
for b, v in nt.items():
    raw = (DATA / 'parity_raw' / f'{b}.log').read_text()
    js = post_text(raw).get_json()
    blk = next((r for r in js['blocks'] if r['block'] == b))
    nb_dec = 'anomaly' if ref[b] >= nb.threshold else 'normal'
    rows.append({'block': b, 'label': 'anomaly' if v['label'] else 'normal', 'events': len(v['events']), 'notebook_score': ref[b], 'flask_score': blk['score'], 'abs_diff': abs(ref[b] - blk['score']), 'notebook_decision': nb_dec, 'flask_decision': blk['decision'], 'trace_identical': blk['events'] == len(v['events'])})
max_diff = max((r['abs_diff'] for r in rows))
agree = sum((r['notebook_decision'] == r['flask_decision'] for r in rows))
parity_pass = max_diff < 1e-05 and agree == len(rows)
json.dump({'tolerance': 1e-05, 'n_blocks': len(rows), 'max_abs_diff': max_diff, 'mean_abs_diff': statistics.fmean((r['abs_diff'] for r in rows)), 'decision_agreement': f'{agree}/{len(rows)}', 'pass': parity_pass, 'notebook_path': 'Cell 7 traces from training-time Drain -> Cells 11/15/19 batched scoring', 'flask_path': 'raw HDFS log lines -> frozen Drain match() -> single-block scoring via POST /predict', 'rows': rows}, open(LOGS / 'parity.json', 'w'), indent=2)
summary += [f"[1] PARITY  n={len(rows)} validation blocks ({sum((r['label'] == 'anomaly' for r in rows))} anomalous)  max |notebook - flask| = {max_diff:.3e}  decisions agree {agree}/{len(rows)}  (tolerance 1e-5) -> {('PASS' if parity_pass else 'FAIL')}", '']
uns = []
for p in sorted((DATA / 'constructed').glob('*.log')) + sorted((DATA / 'unseen').glob('*.log')):
    lab, b = p.stem.split('__')
    grp = 'constructed (not from HDFS_v1)' if p.parent.name == 'constructed' else 'HDFS_v1 after line 600k'
    js = post_text(p.read_text()).get_json()
    blk = next((r for r in js['blocks'] if r['block'] == b))
    uns.append({'file': p.name, 'group': grp, 'block': b, 'true_label': lab, 'lines': js['parse']['lines'], 'events': blk['events'], 'unknown_template_lines': js['parse']['unknown_template_lines'], 'score': blk['score'], 'threshold': js['threshold'], 'decision': blk['decision'], 'correct': blk['decision'] == lab, 'most_surprising_event': blk['most_surprising_event'], 'cpu_latency_ms': js['cpu_latency_ms']})
json.dump({'source': '3 hand-constructed HDFS-format traces with new block IDs, IPs and 2026 timestamps (expected label set by construction); 6 HDFS_v1 blocks first logged after line 600,000 (never parsed by Drain, not in any split; labels from anomaly_label.csv)', 'rows': uns}, open(LOGS / 'unseen.json', 'w'), indent=2)
summary.append('[2] UNSEEN INPUTS')
summary.append(f"    {'block':26s} {'group':31s} {'truth':8s} {'events':>6s} {'unk':>3s} {'score':>7s} {'thresh':>7s} decision ok")
for u in uns:
    summary.append(f"    {u['block']:26s} {u['group']:31s} {u['true_label']:8s} {u['events']:6d} {u['unknown_template_lines']:3d} {u['score']:7.3f} {u['threshold']:7.3f} {u['decision']:8s} {('Y' if u['correct'] else 'N')}")
for g in dict.fromkeys((u['group'] for u in uns)):
    gg = [u for u in uns if u['group'] == g]
    summary.append(f"    {g}: {sum((u['correct'] for u in gg))}/{len(gg)} correct")
summary.append('')
good = (DATA / 'unseen').glob('normal__*.log').__next__().read_text()

def up(data, name):
    return client.post('/predict', data={'file': (io.BytesIO(data), name)}, content_type='multipart/form-data')
cases = [('empty JSON text', lambda: post_text('')), ('whitespace-only text', lambda: post_text('   \n\n  ')), ('JSON text is a number', lambda: client.post('/predict', json={'text': 12345})), ("JSON without 'text' key", lambda: client.post('/predict', json={'log': good})), ('malformed JSON body', lambda: client.post('/predict', data='{text: ', content_type='application/json')), ('non-HDFS text (Apache log)', lambda: post_text('127.0.0.1 - - [10/Oct/2000:13:55:36 -0700] "GET / HTTP/1.0" 200 2326')), ('HDFS lines without block IDs', lambda: post_text('081109 203615 148 INFO dfs.DataNode: Starting DataNode\n')), ('upload with .csv extension', lambda: up(good.encode(), 'trace.csv')), ('binary upload named .log', lambda: up(b'\xff\xfe\x00\x81' * 64, 'trace.log')), ('upload over 25 MB', lambda: up(b'a' * (26 * 1024 * 1024), 'big.log')), ('no text and no file', lambda: client.post('/predict', data={}, content_type='multipart/form-data')), ('over 200,000 lines', lambda: post_text('081109 203615 148 INFO x: y\n' * 200001))]
inv = []
for name, fn in cases:
    r = fn()
    body = r.get_json(silent=True) or {}
    inv.append({'case': name, 'status': r.status_code, 'error': body.get('error'), 'rejected': r.status_code >= 400 and 'blocks' not in body})
json.dump({'rows': inv}, open(LOGS / 'invalid.json', 'w'), indent=2)
summary.append('[3] INVALID INPUTS')
for i in inv:
    summary.append(f"    {i['case']:30s} HTTP {i['status']}  {('REJECTED' if i['rejected'] else 'ACCEPTED!')}  {i['error']}")
summary += [f"    rejected: {sum((i['rejected'] for i in inv))}/{len(inv)}", '']
N = 100
lat_file = max((DATA / 'parity_raw').glob('*.log'), key=lambda p: abs(len(p.read_text().splitlines()) - 16) * -1 if False else -abs(len(p.read_text().splitlines()) - 16))
text = lat_file.read_text()
n_lines = len(text.splitlines())
for _ in range(5):
    post_text(text)
e2e, server = ([], [])
for _ in range(N):
    t0 = time.perf_counter()
    r = post_text(text)
    e2e.append((time.perf_counter() - t0) * 1000)
    server.append(r.get_json()['cpu_latency_ms'])
seq = traces[lat_file.stem]
fwd = []
for _ in range(N):
    t0 = time.perf_counter()
    flask_app.detector.score_trace(seq)
    fwd.append((time.perf_counter() - t0) * 1000)

def st(v):
    return {'mean_ms': statistics.fmean(v), 'p50_ms': float(np.percentile(v, 50)), 'p95_ms': float(np.percentile(v, 95)), 'min_ms': min(v), 'max_ms': max(v)}
lat = {'calls': N, 'torch_threads': torch.get_num_threads(), 'block': lat_file.stem, 'lines': n_lines, 'cpu': platform.processor() or platform.machine(), 'end_to_end_flask_request': st(e2e), 'server_side_predict': st(server), 'lstm_scoring_only': st(fwd)}
json.dump(lat, open(LOGS / 'latency.json', 'w'), indent=2)
summary.append(f'[4] CPU LATENCY  ({N} calls, 1 torch thread, one block of {n_lines} log lines)')
for k in ('end_to_end_flask_request', 'server_side_predict', 'lstm_scoring_only'):
    s = lat[k]
    summary.append(f"    {k:26s} mean {s['mean_ms']:7.3f} ms | p50 {s['p50_ms']:7.3f} | p95 {s['p95_ms']:7.3f}")
(LOGS / 'summary.txt').write_text('\n'.join(summary) + '\n')
print('\n'.join(summary))
