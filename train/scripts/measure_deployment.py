"""Measure a self-contained batch-one ONNX, independently of training and PyTorch."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"runtime/python"))
from unig2p_ort import UniG2POnnx

SHORT = "今日は駅前の図書館まで歩いて行きますね。"
LONG = "今朝は雨が降っていましたが、昼には空が晴れて、駅前の図書館から川沿いの道を通って公園まで歩きました。"


def measure(fn, repeat, warmup):
    for _ in range(warmup):
        fn()
    samples = []
    for i in range(repeat):
        t = time.perf_counter_ns()
        value = fn()
        samples.append((time.perf_counter_ns()-t)/1e6)
        if i == 0:
            expected = value
        elif value != expected:
            raise RuntimeError("Non-deterministic output")
    return {"mean_ms":round(float(np.mean(samples)),3),
            **{f"p{q}_ms":round(float(np.percentile(samples,q)),3) for q in (50,90,95,99)}}, expected


def benchmark(model, repeat=80, warmup=12):
    if repeat < 2 or warmup < 1:
        raise ValueError("Expected at least one warm-up and two measured calls")
    if (len(SHORT), len(LONG)) != (20, 50):
        raise ValueError(f"Invalid lengths {len(SHORT)} {len(LONG)}")
    t = time.perf_counter()
    session = UniG2POnnx.from_file(model, intra_op_threads=1)
    cold_start = (time.perf_counter()-t)*1000
    with model.open("rb") as fp:
        sha = hashlib.file_digest(fp,"sha256").hexdigest()
    report = {"model_sha256":sha, "bytes":model.stat().st_size, "cpu":platform.processor(),
              "platform":platform.platform(), "ort":ort.__version__, "providers":session.single.get_providers(),
              "intra_op_threads":1, "inter_op_threads":1, "batch":1, "warmup":warmup,
              "repeat":repeat, "session_open_ms":round(cold_start,2), "cases":{}}
    if session.single.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("The benchmark must be run on CPU only")
    for name, s, steps in (("fixed20x40",SHORT,40), ("natural20",SHORT,None), ("natural50",LONG,None)):
        def infer():
            if steps and not session.is_nar:
                src = session._encode_input(s,"ja","kana_pron")
                ids = session.single.run(["generated_ids"], {
                    "src_bytes":src,"max_steps":np.asarray(steps,np.int64),"eos_id":np.asarray(-1,np.int64),
                })[0].tolist()
                if len(ids) != steps:
                    raise ValueError("The forced-length benchmark stopped too early")
            else:
                ids = session.generate_ids(s, "ja", "kana_pron", repeat_guard=False)[1:]
            return session._decode_ids(ids), len(ids)
        times, (pred,n) = measure(infer,repeat,warmup)
        report["cases"][name] = dict(text=s,chars=len(s), steps=n, prediction=pred, **times)
        print(name, n, times, flush=True)
    return report


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--repeat",type=int,default=80)
    ap.add_argument("--warmup",type=int,default=12)
    a = ap.parse_args()
    result = benchmark(a.onnx,a.repeat,a.warmup)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n","utf-8")
