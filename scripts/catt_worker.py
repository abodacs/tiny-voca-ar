"""CATT worker for the tashkeel env (py3.10): JSONL texts on stdin, JSONL out.

The main env is Python 3.13, where ``catt_tashkeel`` cannot install; the
``tashkeel`` conda env (3.10) can. ``diacritize.TashkeelCATT`` runs this file
through that interpreter.

    echo '{"text": "مرحبا"}' | /home/abdullah/miniconda3/envs/tashkeel/bin/python scripts/catt_worker.py
"""

import json
import sys

from catt_tashkeel import CATTEncoderDecoder

# EncoderDecoder, per Abdullah: the accurate variant, not the fast EncoderOnly.
model = CATTEncoderDecoder()
for line in sys.stdin:
    if not line.strip():
        continue
    text = json.loads(line)["text"]
    try:
        print(json.dumps({"text": text, "out": model.do_tashkeel(text)}, ensure_ascii=False), flush=True)
    except Exception as failure:
        print(json.dumps({"text": text, "out": None, "error": str(failure)}, ensure_ascii=False), flush=True)
