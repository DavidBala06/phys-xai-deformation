# Roadmap & Jurnal de Experimente — Licență
## *Explicații bazate pe fizică pentru urmărirea deformării țesuturilor moi în timp real*

**Obiectivul lucrării:** Integrarea modelelor fizice (elasticitate biomecanică) în soluții de AI explicabil (XAI) pentru analiza imaginilor medicale endoscopice în timp real (**≤ 33.3 ms / ≥ 30 FPS**).

**Mediu de reproducere:**
- **Python:** `3.12.7`
- **Dependențe:** `pip install -r requirements.txt` (include `torch`, `numpy`, `trimesh`, `matplotlib`, `Pillow`)
- **Mesh de referință (`full_model.obj`, ~200 MB):** descărcat din **C3VD (Colonoscopy 3D Video Dataset, Durr Lab, JHU)** — [https://durrlab.github.io/C3VD/](https://durrlab.github.io/C3VD/). Dacă fișierul nu este prezent local, codul poate rula imediat și pe un mesh tubular sintetic (`use_synthetic=True`).
- **Dataset deformabil țintă (Faza F2):** **C3VD-DEFCOL (C3VDv3)** — [https://durrlab.github.io/C3VDv3/](https://durrlab.github.io/C3VDv3/) | [GitHub DurrLab/C3VDv3](https://github.com/DurrLab/C3VDv3)

## 1. Context din Literatură (De ce merită făcută această temă)

| Lucrare | Ce face & Cifre cheie | Golul (Gap) acoperit de lucrarea noastră |
|---|---|---|
| **Harper et al. (bioRxiv, 2025)** — *PINNs for Real-Time Deformation-Aware AR Surgical Tracking* | Elasticitate FE în funcția de cost pe fantome de ficat/creier: **1.1 mm** eroare (vs. 2.9 mm ICP, 1.8 mm FEM), **22 FPS** (~45.5 ms). | Nu atinge 30 FPS și are **zero evaluare de explicabilitate (XAI)**. |
| **Buchanan et al. (AI Surgery, 2026)** — *Surgical CV for Intraoperative Decision-Support* | Review pe 113 studii chirurgicale: doar **12%** testate real-time, doar **12%** validare externă, doar **8%** standarde de raportare. | Cere „surgical copilots” cu **afișare de încredere și abținere (abstention)** când modelul nu e sigur → reziduurile fizice oferă exact asta. |
| **Banerjee et al. (arXiv:2408.01026)** — *PINNs for Medical Image Analysis: A Survey* | Clasifică integrarea fizicii: (1) Loss/soft constraints, (2) Arhitectură/hard constraints, (3) Hibrid. | Menționează interpretabilitatea doar ca promisiune, **fără teste formale de fidelitate/sanity checks** și fără endoscopie real-time. |
| **Adebayo et al. (NeurIPS 2018)** — *Sanity Checks for Saliency Maps* | Testul de randomizare a greutăților (cascading/independent) + randomizare etichete. Arată că Guided Backprop / Guided Grad-CAM eșuează. | Rulăm exact aceste teste pe **harta noastră de reziduuri fizice** vs. metode post-hoc (Gradient, Integrated Gradients). |
| **C3VD-DEFCOL (arXiv:2606.07891)** — *Deformable Colonoscopy Dataset* | 110 clipuri pe 11 geometrii C3VD cu deformări controlate: **unde peristaltice** + **mișcare ax central**, pe 4 severități (*Rigid, Low, Medium, High*). | Designul exact pentru experimentele noastre de robustețe și generalizare. |
| **PhysGNN (NeurIPS 2022) & MeshGraphNets (ICLR 2021)** | Rețele pe grafuri (`GraphConv`/`GraphSAGE` + JK) pe mesh-uri de țesut moale: **4.3 ms/frame** (~200 FPS), **96–97% noduri < 1 mm**. | Template-ul ideal de arhitectură pentru Faza F2 ca să rămânem lejer sub **33 ms**. |

## 2. Roadmap Complet (Faza F0 → Faza F3)

- **Faza F0 (Finalizată — Baseline inițial):**
  - Încărcare `full_model.obj` (1,269,488 vertexuri), sub-eșantionare la 1,024 noduri prin index-stride, graf 4-NN, MLP 3 straturi + `ColonElasticLoss` pe 1 singură deformare sintetică (`u_y = 0.02 * z`) și vector aleator fix.
  - *Rezultat:* TRE a scăzut de la `1.3983 mm` la `0.0121 mm` (memorare pe 1 exemplu, demonstrând doar că pipeline-ul de mesh + backprop funcționează).

- **Faza F1 (Implementată acum):**
  1. Reparare `requirements.txt` (`trimesh`, `matplotlib`, `Pillow`) + documentare Python `3.12.7` și link C3VD.
  2. Eliminare duplicare: un singur entrypoint principal (`src/run_experiment.py`), module curate în `src/`, `test_pinn.py` redus la smoke test.
  3. Reparare graf de vecini: **Voxel prefilter + Farthest Point Sampling (FPS)** + filtrare muchii după **normalele suprafeței** și distanța mediană (nu mai leagă pereți opuși ai pliurilor colonului).
  4. Upgrade `ColonElasticLoss`: **strain relativ** `((L - L_0)/L_0)^2` + termen de **încovoiere Laplaciană** + returnare **reziduu fizic per nod `R_phys`**.
  5. Dataset multi-deformare (**îndoire, compresie, peristaltism, torsiune, combinate**) cu intrare reală dependentă de deformare (observații parțiale pe 32 noduri ancoră + zgomot) și split **Train (240) / Val (60) / Test (60)**.
  6. Studiu de ablație **λ ∈ {0.0, 0.1, 1.0}** + benchmark de latență (ms / FPS).
  7. Primul test de explicabilitate (XAI): **harta intrinsecă `R_phys`** vs. Gradient Saliency & Integrated Gradients + **Adebayo Cascading Sanity Check** + **AUROC localizare erori**.

- **Faza F2 (Următoarea etapă — Date reale C3VD-DEFCOL & Arhitectură GNN):**
  - Descărcare și integrare secvențe **C3VD-DEFCOL** (mesh-uri deformabile per cadru $\mathbf{X}_t$, depth, RGB, optical flow).
  - Upgrade de la MLP la **PhysGNN (`GraphConv` + Jumping Knowledge)** sau **MeshGraphNet** pe graful de 1,024 noduri (țintă: ~4–10 ms/frame).
  - Conectare encoder vizual/depth ușor (MobileNetV3 / ResNet18 / EndoDAC DV-LoRA) pentru intrare din imagini reale.

- **Faza F3 (Evaluare XAI completă & Redactare teză):**
  - Benchmark XAI complet: Adebayo (cascading + independent + data randomization), Faithfulness (Deletion/Insertion AUC + ROAR-lite), Error Localization AUROC pe deformări *High* și artefacte clinice (C3VDv2), Repeatability/Reproducibility și latență XAI (demonstrând că `R_phys` rămâne ≤ 33 ms, în timp ce IG/SmoothGrad depășesc bugetul real-time).

## 3. Rulare Experimente Faza F1 (Cod Executabil)

> Notebook-ul interactiv pentru rularea acestor experimente se află în [`my_notebook.ipynb`](my_notebook.ipynb).

```python
import sys
from pathlib import Path

# Asigurăm că rădăcina repo-ului este în sys.path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import matplotlib.pyplot as plt
from src.mesh import load_colon_mesh
from src.run_experiment import run_phase1_pipeline

USE_SYNTHETIC = not (ROOT / "full_model.obj").exists() and not (ROOT / "data/full_model.obj").exists()
print(f"ROOT={ROOT} | Python={sys.version.split()[0]} | PyTorch={torch.__version__} | USE_SYNTHETIC={USE_SYNTHETIC}")
```

```python
# 3.1 Comparație eșantionare: Index-Stride (vechi) vs. Voxel+FPS + filtrare normale (nou)
mesh_arg = "synthetic" if USE_SYNTHETIC else str(ROOT / "full_model.obj" if (ROOT / "full_model.obj").exists() else ROOT / "data/full_model.obj")

g_stride = load_colon_mesh(mesh_arg, target_nodes=1024, k_neighbors=6, sampling="stride")
g_fps = load_colon_mesh(mesh_arg, target_nodes=1024, k_neighbors=6, sampling="fps")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, g, title in [
    (axes[0], g_stride, f"Index-Stride (F0): {g_stride.edges.shape[0]} muchii"),
    (axes[1], g_fps, f"Voxel + FPS + Normale (F1): {g_fps.edges.shape[0]} muchii"),
]:
    v = g.rest_vertices.numpy()
    ax.scatter(v[:, 2], v[:, 1], s=6, alpha=0.75)
    ax.set_title(title)
    ax.set_xlabel("Z (mm)")
    ax.set_ylabel("Y (mm)")
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

```python
# 3.2 Rulare completă Faza F1: Train/Val/Test + Ablație λ ∈ {0.0, 0.1, 1.0} + XAI Sanity Check
report = run_phase1_pipeline(
    obj_path=None if USE_SYNTHETIC else mesh_arg,
    use_synthetic=USE_SYNTHETIC,
    target_nodes=1024,
    k_neighbors=6,
    sampling="fps",
    epochs=60,
    lambdas=(0.0, 0.1, 1.0),
    out_dir=ROOT / "results",
)
```

```python
# 3.3 Rezumat tabelar + afișare grafice generate
from IPython.display import Image, display

print("=== Rezultate Test — Ablație λ ===")
print(f"{'λ':>5} | {'Mean TRE (mm)':>13} | {'Max TRE (mm)':>12} | {'<1mm (%)':>8} | {'Phys Loss':>10} | {'Latență (ms)':>12} | {'FPS':>7}")
print("-" * 82)
for row in report["ablation"]:
    print(
        f"{row['lambda_phys']:5.1f} | {row['mean_tre_mm']:13.4f} | {row['max_tre_mm']:12.4f} | "
        f"{row['pct_under_1mm']:8.1f} | {row['phys_loss']:10.6f} | {row['latency_ms']:12.2f} | {row['fps']:7.1f}"
    )

display(Image(filename=str(ROOT / "results/lambda_ablation.png")))
display(Image(filename=str(ROOT / "results/xai_residual_vs_error.png")))
```

## 4. Jurnal de Experimente — Ce am încercat, Rezultate & Pașii Următori

### Ce am încercat până acum
1. **Faza F0 (Baseline pe 1 exemplu):**
   - *Config:* 1,024 noduri prin index-stride, 4-NN fără filtrare normale, MLP 3 straturi, 1 singură deformare (`u_y = 0.02 * z`), input random fix, $\lambda=0.1$, 80 pași.
   - *Rezultat:* Mean TRE a scăzut de la `1.3983 mm` la `0.0121 mm` pe CPU. A confirmat că pipeline-ul de mesh și funcția de cost elastic converg, dar rețeaua doar memora un singur exemplu, iar eșantionarea după index lăsa zone dense și zone rare pe colon.
2. **Faza F1 (Refactorizare + Generalizare + Ablație λ + Primul Test XAI):**
   - *Schimbări:* Cod modularizat în `src/`, `requirements.txt` completat, eșantionare uniformă **Voxel + FPS** + graf filtrat cu normale (elimină muchii false între pliuri), dataset cu **5 tipuri de deformări** (îndoire, compresie, peristaltism, torsiune, combinate) + intrare dependentă de deformare + split **Train/Val/Test**, ablație $\lambda \in \{0.0, 0.1, 1.0\}$, și primul benchmark XAI (**reziduuri fizice `R_phys`** vs. **Gradient / Integrated Gradients** + **Adebayo Cascading Sanity Check**).
   - *Rezultate F1:* *(Rulează celulele 3.1–3.3 de mai sus pe mașina locală cu `full_model.obj` — valorile exacte se salvează automat în `results/phase1_summary.json` și se afișează în tabelul din celula 3.3.)*

### Ce facem imediat după (Next Steps — Faza F2)
1. **Descărcare C3VD-DEFCOL** ([GitHub DurrLab/C3VDv3](https://github.com/DurrLab/C3VDv3)) și conectarea deformărilor reale per cadru ($\mathbf{u}_t = \mathbf{X}_t - \mathbf{X}_0$) pe severitățile *Rigid / Low / Medium / High*.
2. **Înlocuire MLP → PhysGNN (`GraphConv` + Jumping Knowledge)** pe graful de 1,024 noduri, comparând direct `MLP-PINN` vs. `GNN-PINN` ca TRE, procent noduri `< 1 mm` și latență (țintă ≤ 33 ms).
3. **Adăugare encoder vizual/depth** (MobileNetV3 / ResNet18 / EndoDAC) pentru a înlocui observațiile pe noduri ancoră cu imagini endoscopice reale.
4. **Extindere evaluare XAI (Faza F3):** Deletion/Insertion AUC, ROAR-lite, test pe artefacte clinice C3VDv2 (mucus, sânge, ocluzii) și comparație de latență XAI în timp real.
