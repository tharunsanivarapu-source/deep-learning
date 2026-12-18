import json
from pathlib import Path
import torch
ART = Path(__file__).resolve().parents[1] / 'artefacts'
CFG = json.loads((ART / 'config.json').read_text())
V = json.loads((ART / 'vocab.json').read_text())
PAD, UNK = (V['PAD'], V['UNK'])
id_to_index = {e: int(i) for e, i in V['event_to_index'].items()}
VOCAB_SIZE = CFG['vocab_size']
EMB_DIM, HIDDEN_DIM, LSTM_LAYERS = (CFG['embedding_dim'], CFG['hidden'], CFG['layers'])
CPU_SCORE_EVENTS = CFG['cpu_budget']['score_events_per_block']
threshold = CFG['threshold']
device = torch.device('cpu')

def encode(seq):
    return [id_to_index.get(e, UNK) for e in seq]

def windows_from_trace(seq, window=10):
    ids = encode(seq)
    items = []
    for i in range(1, len(ids)):
        ctx = ids[max(0, i - window):i]
        ctx = [PAD] * (window - len(ctx)) + ctx
        items.append((ctx, ids[i]))
    return items

class NextEventLSTM(torch.nn.Module):

    def __init__(self, vocab_size, emb=EMB_DIM, hidden=HIDDEN_DIM, layers=LSTM_LAYERS):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.lstm = torch.nn.LSTM(emb, hidden, num_layers=layers, dropout=0.1 if layers > 1 else 0.0, batch_first=True)
        self.out = torch.nn.Linear(hidden, vocab_size)

    def forward(self, x):
        h, _ = self.lstm(self.emb(x))
        return self.out(h[:, -1, :])

def load_model():
    model = NextEventLSTM(VOCAB_SIZE).to(device)
    model.load_state_dict(torch.load(ART / 'best_lstm.pth', map_location=device)['state_dict'])
    model.eval()
    return model

def lstm_block_scores(traces, model):

    def score_seq(b):
        return traces[b][-CPU_SCORE_EVENTS:]
    blocks = list(traces)
    model.eval()
    out = {b: 0.0 for b in blocks}
    flat, owners = ([], [])
    for b in blocks:
        for x, y in windows_from_trace(score_seq(b)):
            flat.append((x, y))
            owners.append(b)
    if not flat:
        return out
    xs = torch.tensor([x for x, _ in flat], dtype=torch.long)
    ys = torch.tensor([y for _, y in flat], dtype=torch.long)
    chunk = 4096
    with torch.no_grad():
        for start in range(0, len(flat), chunk):
            probs = torch.softmax(model(xs[start:start + chunk].to(device)), dim=-1)
            picked = probs.gather(1, ys[start:start + chunk].to(device).unsqueeze(1)).squeeze(1)
            surprise = (-torch.log(picked.clamp_min(1e-12))).cpu().numpy()
            for b, val in zip(owners[start:start + chunk], surprise):
                if float(val) > out[b]:
                    out[b] = float(val)
    return out
