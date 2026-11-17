import json, os

class TraceLogger:
    def __init__(self, path: str, meta: dict):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._f = open(path, "w")
        self._write({"kind": "meta", **meta})

    def _write(self, rec: dict):
        self._f.write(json.dumps(rec) + "\n")
        self._f.flush()

    def step(self, **fields):
        self._write(fields)

    def close(self, reward: float):
        self._write({"kind": "end", "reward": reward})
        self._f.close()

def read_trace(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
