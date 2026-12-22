# Physically Grounded Explanations for Soft Tissue Deformation Tracking

Prototip pentru lucrarea de licență (*Incorporating physical models into explainable AI solutions for real-time medical image analysis*), orientat spre estimarea în timp real (≤ 33 ms / 30 FPS) a deformării țesuturilor moi în endoscopie / colonoscopie.

## Mediu & Reproductibilitate
- **Versiune Python utilizată:** `Python 3.12.7`
- **Mesh de referință (`full_model.obj`, ~200 MB):** provine din **C3VD (Colonoscopy 3D Video Dataset, Durr Lab, Johns Hopkins University)** — link oficial de descărcare: [https://durrlab.github.io/C3VD/](https://durrlab.github.io/C3VD/)
- **Dataset deformabil țintă (Faza F2):** **C3VD-DEFCOL (C3VDv3)** — [https://durrlab.github.io/C3VDv3/](https://durrlab.github.io/C3VDv3/) | [GitHub DurrLab/C3VDv3](https://github.com/DurrLab/C3VDv3)
- Fișierul `full_model.obj` nu este inclus în Git (vezi `.gitignore`). Plasează-l în rădăcina proiectului sau în `data/full_model.obj` — sau rulează imediat cu `--synthetic-mesh` (fără descărcare).

## Structura Proiectului (Faza F1 — Modularizată)
```text
.
├── README.md
├── requirements.txt                # Include torch, numpy, trimesh, matplotlib, Pillow
├── test_pinn.py                    # Smoke test rapid (fără cod duplicat)
├── notebooks/
│   └── roadmap_si_experimente.ipynb # Roadmap complet + experimente + jurnal în română
├── src/
│   ├── mesh.py                     # Voxel + Farthest Point Sampling + graf filtrat cu normale
│   ├── physics.py                  # Strain relativ + încovoiere Laplaciană + reziduuri per nod
│   ├── dataset.py                  # Multi-deformare (îndoire, compresie, peristaltism, torsiune) + Train/Val/Test
│   ├── models.py                   # ColonDeformationPINN
│   ├── xai.py                      # Reziduuri fizice intrinseci, Gradient/IG, Adebayo Sanity Check
│   └── run_experiment.py           # SINGURUL script principal de experimente (ablație λ + XAI + grafice)
└── results/                        # Grafice și phase1_summary.json
```

## Instalare & Rulare

```bash
# 1. Creează și activează mediul virtual (Python 3.12.7)
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # Linux/macOS

# 2. Instalează dependențele
pip install -r requirements.txt

# 3. Rulează experimentul complet (ablație λ ∈ {0, 0.1, 1} + XAI + grafice)
python -m src.run_experiment

# Sau fără full_model.obj (pe mesh tubular sintetic):
python -m src.run_experiment --synthetic-mesh

# Verificare rapidă (smoke test):
python test_pinn.py
```
