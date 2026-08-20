"""OralAMP training script. Run: python train.py"""
import os, warnings
os.environ['HF_HOME'] = os.path.join(os.environ.get('TEMP', '.'), 'hf_cache')
warnings.filterwarnings('ignore')
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
import requests
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import roc_auc_score, accuracy_score
import joblib

AAs = "ACDEFGHIKLMNPQRSTVWY"

def fetch_fasta(query, size):
    url = f"https://rest.uniprot.org/uniprotkb/search?query={query}&format=fasta&size={size}"
    r = requests.get(url, timeout=60, verify=False)
    seqs = []
    for block in r.text.split('>')[1:]:
        lines = block.split('\n')
        seq = ''.join(lines[1:]).replace('\n', '').replace(' ', '')
        if 10 <= len(seq) <= 120:
            seqs.append(seq)
    return seqs

def aac(seq): return [seq.count(a) / len(seq) for a in AAs]

def dipep(seq):
    idx = {a + b: i for i, a in enumerate(AAs) for b in AAs}
    f = [0.0] * 400
    for i in range(len(seq) - 1):
        d = seq[i:i + 2]
        if d in idx: f[idx[d]] += 1
    tot = max(1, len(seq) - 1)
    return [x / tot for x in f]

def main():
    print("Downloading data...")
    pos = fetch_fasta("keyword:KW-0929+AND+reviewed:true", 300)
    neg = fetch_fasta("reviewed:true+AND+NOT+keyword:KW-0929+AND+length:[20+TO+120]", 300)
    n = min(len(pos), len(neg)); pos, neg = pos[:n], neg[:n]
    seqs = pos + neg
    labels = np.array([1] * n + [0] * n)

    print("Extracting ESM-2 features...")
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
    model = AutoModel.from_pretrained("facebook/esm2_t6_8M_UR50D").eval()

    def esm_meanmax(seq):
        inp = tok(seq, return_tensors="pt")
        with torch.no_grad():
            out = model(**inp)
        h = out.last_hidden_state[0]
        return torch.cat([h.mean(0), h.max(0).values]).numpy()

    X_esm = np.array([esm_meanmax(s) for s in seqs])
    X_hand = np.array([aac(s) + dipep(s) for s in seqs])

    idx = np.arange(2 * n)
    tr_va, te = train_test_split(idx, test_size=0.3, random_state=42, stratify=labels)
    tr, va = train_test_split(tr_va, test_size=0.2143, random_state=42, stratify=labels[tr_va])

    print("Training OralAMP (stacking)...")
    base = [('rf', RandomForestClassifier(n_estimators=300, random_state=42)),
            ('svm', make_pipeline(StandardScaler(), SVC(probability=True, random_state=42))),
            ('mlp', make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=800, random_state=42)))]
    clf = StackingClassifier(estimators=base, final_estimator=LogisticRegression(max_iter=1000), cv=5)
    clf.fit(X_esm[tr], labels[tr])
    p = clf.predict_proba(X_esm[te])[:, 1]
    print(f"Test AUC={roc_auc_score(labels[te], p):.3f} ACC={accuracy_score(labels[te], clf.predict(X_esm[te])):.3f}")

    os.makedirs('models', exist_ok=True)
    joblib.dump(clf, 'models/oralamp.joblib')
    print("Saved models/oralamp.joblib")

if __name__ == '__main__':
    main()
