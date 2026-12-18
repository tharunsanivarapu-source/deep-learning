import html
import os
from flask import Flask, jsonify, request
from inference import LogDetector, InputError
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024
detector = LogDetector(num_threads=int(os.environ.get('TORCH_THREADS', '1')))
FORM = '<!doctype html><title>HDFS log anomaly detector</title>\n<h2>HDFS log anomaly detector (Drain + next-event LSTM)</h2>\n<form method=post action=/predict enctype=multipart/form-data>\n<p><textarea name=text rows=12 cols=110 placeholder="Paste raw HDFS log lines"></textarea></p>\n<p>or upload a .log/.txt file: <input type=file name=file accept=.log,.txt></p>\n<input type=hidden name=ui value=1>\n<p><input type=submit value=Score></p></form>'

@app.get('/')
def index():
    return FORM

@app.get('/health')
def health():
    return jsonify(status='ok', threshold=detector.threshold, window=detector.window, vocab=len(detector.event_to_index))

@app.post('/predict')
def predict():
    try:
        if request.is_json:
            body = request.get_json(silent=True) or {}
            text = body.get('text')
        elif 'file' in request.files and request.files['file'].filename:
            f = request.files['file']
            if not f.filename.lower().endswith(('.log', '.txt')):
                raise InputError('Only .log or .txt files are accepted.', 415)
            raw = f.read()
            try:
                text = raw.decode('utf-8')
            except UnicodeDecodeError:
                raise InputError('File is not UTF-8 text.', 415)
        else:
            text = request.form.get('text')
        res = detector.predict(text)
        if request.form.get('ui'):
            return (result_page(res), 200)
        return (jsonify(res), 200)
    except InputError as exc:
        if request.form.get('ui'):
            return (f"<!doctype html><title>Error</title><h2>Input rejected</h2><p style='color:#b00'>{html.escape(str(exc))}</p><p><a href='/'>Try again</a></p>", exc.status)
        return (jsonify(error=str(exc)), exc.status)

def result_page(res):
    rows = ''.join((f"<tr><td>{html.escape(r['block'])}</td><td align=right>{r['events']}</td><td align=right>{r['score']:.3f}</td><td style='color:{('#b00' if r['decision'] == 'anomaly' else '#060')}'><b>{r['decision'].upper()}</b></td><td align=right>{r['score'] - res['threshold']:+.3f}</td><td>{html.escape(str(r['most_surprising_event']))}</td></tr>" for r in res['blocks']))
    p = res['parse']
    return f"""<!doctype html><title>Result</title>\n<h2>HDFS log anomaly detector: result</h2>\n<p>{res['n_blocks']} block(s) scored, <b>{res['flagged']}</b> flagged. Threshold {res['threshold']:.3f}\n(99th percentile of normal validation block scores). Lines: {p['lines']}, non-HDFS lines skipped: {p['non_hdfs_lines']},\nlines with an unknown template: {p['unknown_template_lines']}. CPU time {res['cpu_latency_ms']:.1f} ms.</p>\n<table border=1 cellpadding=4 style="border-collapse:collapse"><tr><th>Block</th><th>Events</th>\n<th>Score (max surprise, nats)</th><th>Decision</th><th>Margin vs threshold</th><th>Most surprising event</th></tr>{rows}</table>\n<p style="max-width:720px;color:#444">What this is for: a coursework demonstration that flags HDFS blocks whose event\nsequence a small next-event LSTM finds surprising. It was trained on a 600,000-line subsample of the 2008 HDFS_v1\nlogs; on validation it found about 57% of anomalous blocks but also raised many false alerts. Treat a flag as a\nprompt to read the log, not as a diagnosis.</p><p><a href="/">Score more logs</a></p>"""

@app.errorhandler(413)
def too_large(_):
    return (jsonify(error='Upload larger than 25 MB.'), 413)
if __name__ == '__main__':
    app.run(host='127.0.0.1', port=int(os.environ.get('PORT', '5000')))
