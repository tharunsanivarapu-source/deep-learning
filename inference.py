from __future__ import annotations
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import torch
from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence
from drain3.template_miner_config import TemplateMinerConfig
ART = Path(__file__).resolve().parent / 'artefacts'
block_re = re.compile('blk_-?\\d+')
mask_block = re.compile('blk_-?\\d+')
mask_ip = re.compile('\\b(?:\\d{1,3}\\.){3}\\d{1,3}(?::\\d+)?\\b')
mask_num = re.compile('(?<![\\w])-?\\d+(?![\\w])')
HDFS_LINE = re.compile('^\\d{6} \\d{6} \\d+ (INFO|WARN|ERROR|DEBUG|FATAL) \\S+: ')
MAX_LINES = 200000

def pre_mask(message):
    s = mask_block.sub('<BLOCK>', message)
    s = mask_ip.sub('<IP>', s)
    return mask_num.sub('<NUM>', s)

class InputError(ValueError):

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status

class NextEventLSTM(torch.nn.Module):

    def __init__(self, vocab_size, emb=16, hidden=16, layers=1, pad=0):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab_size, emb, padding_idx=pad)
        self.lstm = torch.nn.LSTM(emb, hidden, num_layers=layers, dropout=0.1 if layers > 1 else 0.0, batch_first=True)
        self.out = torch.nn.Linear(hidden, vocab_size)

    def forward(self, x):
        h, _ = self.lstm(self.emb(x))
        return self.out(h[:, -1, :])

class LogDetector:

    def __init__(self, art=ART, num_threads=1):
        torch.set_num_threads(num_threads)
        art = Path(art)
        self.cfg = json.loads((art / 'config.json').read_text())
        v = json.loads((art / 'vocab.json').read_text())
        self.PAD, self.UNK = (int(v['PAD']), int(v['UNK']))
        self.event_to_index = {k: int(i) for k, i in v['event_to_index'].items()}
        tv = json.loads((art / 'template_vocab.json').read_text())
        self.cluster_to_event = {int(k): e for k, e in tv['cluster_to_event'].items()}
        self.templates = tv.get('cluster_templates', {})
        p = self.cfg['parser']
        mc = TemplateMinerConfig()
        mc.drain_sim_th, mc.drain_depth, mc.drain_max_children = (p['drain_sim_th'], p['drain_depth'], p['drain_max_children'])
        self.miner = TemplateMiner(FilePersistence(str(art / 'drain_state.json')), mc)
        self.window = int(self.cfg['window'])
        self.max_events = int(self.cfg['cpu_budget']['score_events_per_block'])
        self.threshold = float(self.cfg['threshold'])
        self.tie_eps = 1e-05
        self.net = NextEventLSTM(int(self.cfg['vocab_size']), self.cfg['embedding_dim'], self.cfg['hidden'], self.cfg['layers'], self.PAD)
        ck = torch.load(art / 'best_lstm.pth', map_location='cpu', weights_only=True)
        self.net.load_state_dict(ck['state_dict'] if 'state_dict' in ck else ck)
        self.net.eval()

    def parse(self, text: str):
        if not isinstance(text, str) or not text.strip():
            raise InputError('No log text supplied (empty input).', 400)
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(lines) > MAX_LINES:
            raise InputError(f'Too many lines ({len(lines)} > {MAX_LINES}).', 413)
        events, bad, unk = (defaultdict(list), 0, 0)
        for ln in lines:
            if not HDFS_LINE.match(ln):
                bad += 1
                continue
            parts = ln.split(' ', 3)
            blocks = block_re.findall(ln)
            if not blocks:
                continue
            ts = int(datetime.strptime(parts[0] + ' ' + parts[1], '%y%m%d %H%M%S').replace(tzinfo=timezone.utc).timestamp())
            c = self.miner.match(pre_mask(parts[3]))
            eid = self.cluster_to_event.get(int(c.cluster_id)) if c is not None else None
            unk += eid is None
            for b in blocks:
                events[b].append((ts, eid))
        if bad == len(lines):
            raise InputError("No line matches the HDFS log format 'yymmdd HHMMSS pid LEVEL component: message'.", 422)
        if not events:
            raise InputError('No HDFS block IDs (blk_...) found in the input.', 422)
        traces = {b: [e for _, e in sorted(v, key=lambda t: t[0])] for b, v in events.items()}
        return (traces, {'lines': len(lines), 'non_hdfs_lines': bad, 'unknown_template_lines': int(unk)})

    def encode(self, seq):
        return [self.event_to_index.get(e, self.UNK) if e is not None else self.UNK for e in seq]

    def windows(self, seq):
        ids = self.encode(seq)
        out = []
        for i in range(1, len(ids)):
            ctx = ids[max(0, i - self.window):i]
            out.append(([self.PAD] * (self.window - len(ctx)) + ctx, ids[i]))
        return out

    def score_trace(self, seq):
        items = self.windows(seq[-self.max_events:])
        if not items:
            return (0.0, None)
        xs = torch.tensor([x for x, _ in items], dtype=torch.long)
        ys = torch.tensor([y for _, y in items], dtype=torch.long)
        with torch.no_grad():
            probs = torch.softmax(self.net(xs), dim=-1)
            s = -torch.log(probs.gather(1, ys.unsqueeze(1)).squeeze(1).clamp_min(1e-12))
        k = int(torch.argmax(s))
        return (float(s[k]), k + 1)

    def predict(self, text):
        t0 = time.perf_counter()
        traces, info = self.parse(text)
        rows = []
        for b, seq in traces.items():
            sc, pos = self.score_trace(seq)
            tail = seq[-self.max_events:]
            rows.append({'block': b, 'events': len(seq), 'score': sc, 'decision': 'anomaly' if sc >= self.threshold - self.tie_eps else 'normal', 'most_surprising_event': tail[pos] if pos is not None else None})
        ms = (time.perf_counter() - t0) * 1000
        return {'threshold': self.threshold, 'tie_tolerance': self.tie_eps, 'n_blocks': len(rows), 'flagged': sum((r['decision'] == 'anomaly' for r in rows)), 'blocks': rows, 'parse': info, 'cpu_latency_ms': round(ms, 3), 'cpu_latency_ms_per_block': round(ms / max(len(rows), 1), 3)}
