"""OralAMP web demo. Run: python app.py  (requires models/oralamp.joblib from train.py)"""
import os
os.environ['HF_HOME'] = os.path.join(os.environ.get('TEMP', '.'), 'hf_cache')
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
import joblib
import gradio as gr

AAs = "ACDEFGHIKLMNPQRSTVWY"

def aac(seq): return [seq.count(a) / len(seq) for a in AAs]

def dipep(seq):
    idx = {a + b: i for i, a in enumerate(AAs) for b in AAs}
    f = [0.0] * 400
    for i in range(len(seq) - 1):
        d = seq[i:i + 2]
        if d in idx: f[idx[d]] += 1
    tot = max(1, len(seq) - 1)
    return [x / tot for x in f]

_state = {}

def load():
    if 'clf' not in _state:
        _state['tok'] = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
        _state['model'] = AutoModel.from_pretrained("facebook/esm2_t6_8M_UR50D").eval()
        _state['clf'] = joblib.load("models/oralamp.joblib")

def esm_meanmax(seq):
    inp = _state['tok'](seq, return_tensors="pt")
    with torch.no_grad():
        out = _state['model'](**inp)
    h = out.last_hidden_state[0]
    return torch.cat([h.mean(0), h.max(0).values]).numpy()

def predict(sequence):
    load()
    sequence = ''.join(sequence.split()).upper()
    if len(sequence) < 10 or len(sequence) > 120:
        return "请输入 10-120 个氨基酸组成的序列"
    x = np.hstack([esm_meanmax(sequence), np.array(aac(sequence) + dipep(sequence))])
    prob = float(_state['clf'].predict_proba(x.reshape(1, -1))[0, 1])
    label = "AMP（抗菌肽）" if prob >= 0.5 else "non-AMP（非抗菌肽）"
    return f"{label}，AMP 概率 = {prob:.3f}"

iface = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(label="肽序列（如 GIGDPVTCLKSGAICHPVFCPRRYKQIGTCGLPGTKCCKKP）"),
    outputs="text",
    title="OralAMP",
    description="基于 ESM-2 蛋白语言模型的抗菌肽识别（口腔方向）"
)
iface.launch()
