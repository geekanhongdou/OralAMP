# OralAMP

Protein Language Model-based Identification of Antimicrobial Peptides Targeting Oral Pathogens.

## 结构
- `main.tex` — LaTeX 论文（Overleaf 直接编译）
- `figures/` — 论文插图
- `train.py` — 训练脚本（下载数据 → 提取 ESM-2 特征 → Stacking 集成 → 保存模型）
- `app.py` — Gradio Web Demo（`python app.py`）
- `requirements.txt` — 依赖

## 快速开始
```bash
pip install -r requirements.txt
python train.py     # 训练并保存 models/oralamp.joblib
python app.py       # 启动 Web Demo
```

## 核心结果（初步，UniProt 通用 AMP 数据）
- ESM-2 特征显著优于手工特征（AUC 0.953 vs 0.845）
- Stacking 集成比单模型提升（AUC 0.945 → 0.953）

## 后续工作
- 接入 APD3 / dbAMP / DBAASP 的口腔致病菌 MIC 标注，做「口腔菌特化」
- 对比 AMPActiPred / iAMP 等现有工具
- 发布在线 Web Server
