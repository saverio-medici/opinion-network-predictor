# Opinion Network Predictor

> Early Warning System per anticipare la frammentazione di reti sociali adattive
> in *Echo Chambers*, tramite *Surrogate Modeling* con Random Forest.
>
> Early Warning System to anticipate the fragmentation of adaptive social
> networks into *Echo Chambers*, via *Surrogate Modeling* with a Random Forest.

Progetto d'esame — *Reti e sistemi complessi: dai social network alle reti neurali*
Politecnico di Torino, A.a. 2025/2026 — Stefano Micera, Saverio Medici.

---

## Italiano

### Descrizione

Il progetto studia la **polarizzazione ideologica** come transizione di fase
topologica in reti sociali adattive. Un simulatore ad agenti combina la dinamica
delle opinioni di **Deffuant** (a confidenza limitata) con un meccanismo di
**rewiring** ibrido (chiusura triadica + ricerca globale vincolata).

Invece di integrare numericamente l'intera dinamica, si adotta il paradigma del
**Surrogate Modeling**: un classificatore **Random Forest** apprende, in modo
*topology-agnostic*, a prevedere lo stato asintotico della rete a `t = 50`
(consenso vs. Echo Chambers) osservando solo le metriche topologiche precoci
estratte a `t = 10`.

### Struttura del progetto

```text
opinion-network-predictor/
├── src/
│   ├── simulation.py          # Motore: create_network, run_step, compute_features, check_echo_chamber
│   ├── generate_dataset.py    # Esperimento Monte Carlo -> data/dataset.csv (1500 simulazioni)
│   └── train_predictor.py     # Addestramento Random Forest -> models/rf_model.pkl
├── analisi_risultati.ipynb    # Analisi esplorativa, grafici e valutazione del modello
├── data/dataset.csv           # Dataset generato (gia' incluso)
├── models/rf_model.pkl        # Modello addestrato (gia' incluso)
├── img/                       # Figure usate nella relazione
├── pyproject.toml             # Dipendenze del progetto (versioni fissate)
├── requirements.txt           # Elenco dipendenze (alternativa non pinnata)
└── README.md
```

### Requisiti

- **Python 3.11, 3.12 o 3.13** — `scikit-learn==1.8.0` (usato per serializzare
  `models/rf_model.pkl`) richiede Python ≥3.11; le wheel precompilate delle
  dipendenze pinnate non coprono ancora Python 3.14.
- Le dipendenze sono dichiarate in [`pyproject.toml`](pyproject.toml) con versioni esatte.

### Installazione (Windows / PowerShell)

```powershell
# 1. Posizionarsi nella cartella del progetto
cd "opinion-network-predictor"

# 2. Creare il virtual environment
python -m venv .venv

# 3. Attivare il virtual environment
.\.venv\Scripts\Activate.ps1

# 4. Aggiornare pip
python -m pip install --upgrade pip

# 5. Installare le dipendenze dal pyproject.toml
pip install .

# (opzionale) installare anche gli strumenti per il notebook
pip install ".[notebook]"
```

Se PowerShell blocca l'attivazione dello script, eseguire una volta:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Per uscire dal virtual environment: `deactivate`.

### Utilizzo

Gli script `generate_dataset.py` e `train_predictor.py` usano percorsi relativi
(`../data`, `../models`) e vanno eseguiti **dalla cartella `src/`**:

```powershell
cd src
python generate_dataset.py     # rigenera data/dataset.csv (~1500 simulazioni)
python train_predictor.py      # riaddestra e salva models/rf_model.pkl
cd ..
```

Il notebook `analisi_risultati.ipynb` va invece eseguito **dalla cartella radice**
del progetto (usa `from src.simulation import ...` e i percorsi `data/`, `models/`):

```powershell
jupyter lab analisi_risultati.ipynb
```

`data/dataset.csv` e `models/rf_model.pkl` sono gia' inclusi: il notebook puo'
essere eseguito direttamente senza rigenerarli.

---

## English

### Description

This project studies **ideological polarization** as a topological phase
transition in adaptive social networks. An agent-based simulator couples the
**Deffuant** bounded-confidence opinion dynamics with a hybrid **rewiring**
mechanism (triadic closure + constrained global search).

Instead of numerically integrating the full dynamics, it adopts the
**Surrogate Modeling** paradigm: a **Random Forest** classifier learns, in a
*topology-agnostic* way, to predict the network's asymptotic state at `t = 50`
(consensus vs. Echo Chambers) from the early topological metrics observed at
`t = 10`.

### Project structure

```text
opinion-network-predictor/
├── src/
│   ├── simulation.py          # Engine: create_network, run_step, compute_features, check_echo_chamber
│   ├── generate_dataset.py    # Monte Carlo experiment -> data/dataset.csv (1500 simulations)
│   └── train_predictor.py     # Random Forest training -> models/rf_model.pkl
├── analisi_risultati.ipynb    # Exploratory analysis, plots and model evaluation
├── data/dataset.csv           # Generated dataset (already included)
├── models/rf_model.pkl        # Trained model (already included)
├── img/                       # Figures used in the report
├── pyproject.toml             # Project dependencies (pinned versions)
├── requirements.txt           # Dependency list (unpinned alternative)
└── README.md
```

### Requirements

- **Python 3.11, 3.12 or 3.13** — `scikit-learn==1.8.0` (used to serialize
  `models/rf_model.pkl`) requires Python ≥3.11; the prebuilt wheels of the
  pinned dependencies do not cover Python 3.14 yet.
- Dependencies are declared in [`pyproject.toml`](pyproject.toml) with exact versions.

### Installation (Windows / PowerShell)

```powershell
# 1. Move into the project folder
cd "opinion-network-predictor"

# 2. Create the virtual environment
python -m venv .venv

# 3. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 4. Upgrade pip
python -m pip install --upgrade pip

# 5. Install dependencies from pyproject.toml
pip install .

# (optional) also install the notebook tooling
pip install ".[notebook]"
```

If PowerShell blocks the activation script, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

To leave the virtual environment: `deactivate`.

### Usage

The `generate_dataset.py` and `train_predictor.py` scripts use relative paths
(`../data`, `../models`) and must be run **from the `src/` folder**:

```powershell
cd src
python generate_dataset.py     # regenerates data/dataset.csv (~1500 simulations)
python train_predictor.py      # retrains and saves models/rf_model.pkl
cd ..
```

The `analisi_risultati.ipynb` notebook must instead be run **from the project
root** (it uses `from src.simulation import ...` and the `data/`, `models/` paths):

```powershell
jupyter lab analisi_risultati.ipynb
```

`data/dataset.csv` and `models/rf_model.pkl` are already included, so the
notebook can be run directly without regenerating them.
