import json, sys, time
from pathlib import Path
APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
t0 = time.perf_counter()
import app as flask_app
load_ms = (time.perf_counter() - t0) * 1000
c = flask_app.app.test_client()
f = sorted((APP / 'tests/data/unseen').glob('*.log'))[0]
t1 = time.perf_counter()
c.post('/predict', json={'text': f.read_text()})
first_ms = (time.perf_counter() - t1) * 1000
out = {'import_and_load_artefacts_ms': round(load_ms, 1), 'first_request_ms': round(first_ms, 1), 'input': f.name}
json.dump(out, open(APP / 'logs/cold_start.json', 'w'), indent=2)
print(out)
