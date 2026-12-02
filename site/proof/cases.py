"""Print the browser proof's cases as JSON: the 43 eval sentences and the 92 harakat sentences.

    PYTHONPATH=src python3 site/proof/cases.py > /tmp/cases.json
"""
import json

from tiny_voca.evalset import cases as eval_cases
from tiny_voca.harakat import cases as h3_cases

rows = [{"set": "eval", "id": c["id"], "text": c["text"]} for c in eval_cases()]
rows += [{"set": "h3", "id": c["id"], "text": c["text"]} for c in h3_cases()]
print(json.dumps(rows, ensure_ascii=False))
