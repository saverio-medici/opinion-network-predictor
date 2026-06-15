# Opinion Network Predictor

> Sistema di allerta precoce che, dalle sole metriche topologiche osservate nelle
> prime fasi di una rete sociale adattiva, prevede se essa collasserà in *Echo
> Chambers* (classificazione) e *quanto* si polarizzerà (regressione).
>
> Early-warning system that, from the early topological metrics of an adaptive
> social network, predicts whether it will collapse into *Echo Chambers*
> (classification) and *how much* it will polarize (regression).

---

## Italiano

### Descrizione

Il progetto studia la **polarizzazione ideologica** come transizione di fase
topologica in reti sociali adattive. Un simulatore ad agenti accoppia la dinamica
delle opinioni di **Deffuant** (a confidenza limitata) con un **rewiring** ibrido
(chiusura triadica + ricerca globale vincolata): gli archi fra opinioni distanti
si spezzano e si riallacciano fra nodi simili.

Invece di integrare l'intera dinamica, si adotta il paradigma del **Surrogate
Modeling**: la simulazione completa è eseguita una sola volta per costruire il
dataset, poi due modelli imparano a leggere l'esito asintotico a `t = 50` dalle
sole metriche topologiche precoci a `t = 10`, in modo **topology-agnostic** (senza
conoscere il modello generativo della rete). Doppio deliverable:

- **Classificatore Random Forest** — *la rete diventerà un Echo Chamber? (sì/no)*.
  L'etichetta a `t = 50` è calcolata via **community detection di Girvan–Newman**
  e **modularità Q**: la rete è frammentata se le comunità sono internamente coese
  *e* in disaccordo fra loro (le opinioni medie di almeno due comunità distano
  più di `ε`).
- **Surrogati di regressione SVR e GPR** — *quanto* si polarizzerà, ovvero la
  deviazione standard delle opinioni a `t = 50`.

### Struttura del progetto

```text
opinion-network-predictor/
├── src/
│   ├── simulation.py            # create_network, run_step, compute_features,
│   │                            #   community_partition, detect_echo_chamber
│   ├── generate_dataset.py      # esperimento Monte Carlo -> data/dataset.csv (1500 sim.)
│   ├── train_predictor.py       # addestra RF + SVR + GPR -> models/*.pkl
│   └── analisi_risultati.ipynb  # analisi esplorativa, grafici e valutazione
├── data/dataset.csv             # dataset generato (già incluso)
├── models/
│   ├── rf_model.pkl             # Random Forest (classificazione)
│   ├── svr_model.pkl            # Support Vector Regression
│   └── gpr_model.pkl            # Gaussian Process Regression
├── img/                         # figure prodotte dal notebook
├── pyproject.toml               # dipendenze (versioni fissate)
└── README.md
```

### Requisiti

- **Python 3.11, 3.12 o 3.13** (`scikit-learn==1.8.0`, usato per serializzare i
  modelli, richiede ≥3.11; le wheel pinnate non coprono ancora 3.14).
- Dipendenze dichiarate in [`pyproject.toml`](pyproject.toml) con versioni esatte.

### Installazione

```powershell
# Dalla cartella del progetto
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows / PowerShell
# source .venv/bin/activate          # Linux / macOS

python -m pip install --upgrade pip
pip install .                        # dipendenze dal pyproject.toml
pip install ".[notebook]"            # (opzionale) JupyterLab + ipykernel
```

Se PowerShell blocca l'attivazione: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### Utilizzo

Tutti gli script e il notebook usano percorsi relativi (`../data`, `../models`,
`../img`) e import diretti (`from simulation import ...`): vanno eseguiti **dalla
cartella `src/`**.

```powershell
cd src
python generate_dataset.py     # rigenera data/dataset.csv — ATTENZIONE: ~10h
                               #   (Girvan–Newman gira a t=10 e a t=50 per ogni run)
python train_predictor.py      # riaddestra e salva rf_/svr_/gpr_model.pkl
jupyter lab analisi_risultati.ipynb
```

`data/dataset.csv` e i tre modelli `.pkl` sono **già inclusi**: il notebook può
essere eseguito senza rigenerarli.

### Risultati principali

- **Classificazione (RF):** accuratezza **96.3%**, *recall* sulla classe Echo
  Chamber **98%** (test set di 300 reti).
- **Regressione (polarizzazione finale):** R² = **0.982** (SVR) e **0.986** (GPR).
- **Vulnerabilità per topologia:** Barabási–Albert **86.4%**, Erdős–Rényi
  **65.4%**, Watts–Strogatz **50.4%** di reti sfociate in Echo Chamber.

### Modello dei dati

Ogni riga di `data/dataset.csv` è una simulazione. **Feature di input (a `t = 10`)**:
`avg_degree`, `std_degree`, `max_degree`, `clustering`, `num_components`,
`giant_comp_size`, `path_length`, `assortativity`, `opinion_std`, `modularity`
(10 in totale). **Colonne a `t = 50`** (escluse dalle feature per evitare data
leakage): `target_echo_chamber` (etichetta), `opinion_polarization_t50` (target di
regressione), `num_communities_t50`, `modularity_q_t50`. **Identificativi**:
`topology`, `sim_id`.

Parametri della simulazione: `N = 300`, `ε = 0.5`, `μ = 0.3`, grado medio casuale
in `[4, 12]`, feature a `t = 10`, etichetta a `t = 50`, 500 simulazioni × 3
topologie = **1500**. Iperparametri scelti via `GridSearchCV` (RF, SVR) e massima
verosimiglianza marginale (GPR).

### Autori

Saverio Medici · Stefano Micera — *Reti e sistemi complessi*, Politecnico di Torino.

---

## English

### Description

The project studies **ideological polarization** as a topological phase transition
in adaptive social networks. An agent-based simulator couples the **Deffuant**
bounded-confidence opinion dynamics with a hybrid **rewiring** mechanism (triadic
closure + constrained global search): edges between distant opinions break and
reconnect between similar nodes.

Instead of integrating the full dynamics, it adopts the **Surrogate Modeling**
paradigm: the full simulation is run once to build the dataset, then two models
learn to read the asymptotic state at `t = 50` from the early topological metrics
at `t = 10`, in a **topology-agnostic** way. Two deliverables:

- **Random Forest classifier** — *will the network become an Echo Chamber?
  (yes/no)*. The `t = 50` label is computed via **Girvan–Newman community
  detection** and **modularity Q**: the network is fragmented when communities are
  internally cohesive *and* in disagreement (the mean opinions of at least two
  communities differ by more than `ε`).
- **SVR and GPR regression surrogates** — *how much* it will polarize, i.e. the
  standard deviation of opinions at `t = 50`.

### Project structure

```text
opinion-network-predictor/
├── src/
│   ├── simulation.py            # create_network, run_step, compute_features,
│   │                            #   community_partition, detect_echo_chamber
│   ├── generate_dataset.py      # Monte Carlo experiment -> data/dataset.csv (1500 sims)
│   ├── train_predictor.py       # trains RF + SVR + GPR -> models/*.pkl
│   └── analisi_risultati.ipynb  # exploratory analysis, plots and evaluation
├── data/dataset.csv             # generated dataset (already included)
├── models/
│   ├── rf_model.pkl             # Random Forest (classification)
│   ├── svr_model.pkl            # Support Vector Regression
│   └── gpr_model.pkl            # Gaussian Process Regression
├── img/                         # figures produced by the notebook
├── pyproject.toml               # dependencies (pinned versions)
└── README.md
```

### Requirements

- **Python 3.11, 3.12 or 3.13** (`scikit-learn==1.8.0`, used to serialize the
  models, requires ≥3.11; the pinned wheels do not cover 3.14 yet).
- Dependencies declared in [`pyproject.toml`](pyproject.toml) with exact versions.

### Installation

```powershell
# From the project folder
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows / PowerShell
# source .venv/bin/activate          # Linux / macOS

python -m pip install --upgrade pip
pip install .                        # dependencies from pyproject.toml
pip install ".[notebook]"            # (optional) JupyterLab + ipykernel
```

If PowerShell blocks activation: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### Usage

All scripts and the notebook use relative paths (`../data`, `../models`, `../img`)
and direct imports (`from simulation import ...`), so they must be run **from the
`src/` folder**.

```powershell
cd src
python generate_dataset.py     # regenerates data/dataset.csv — WARNING: ~10h
                               #   (Girvan–Newman runs at t=10 and t=50 per run)
python train_predictor.py      # retrains and saves rf_/svr_/gpr_model.pkl
jupyter lab analisi_risultati.ipynb
```

`data/dataset.csv` and the three `.pkl` models are **already included**, so the
notebook can be run without regenerating them.

### Key results

- **Classification (RF):** accuracy **96.3%**, *recall* on the Echo Chamber class
  **98%** (300-network test set).
- **Regression (final polarization):** R² = **0.982** (SVR) and **0.986** (GPR).
- **Vulnerability by topology:** Barabási–Albert **86.4%**, Erdős–Rényi **65.4%**,
  Watts–Strogatz **50.4%** of networks ending in Echo Chambers.

### Data model

Each row of `data/dataset.csv` is one simulation. **Input features (at `t = 10`)**:
`avg_degree`, `std_degree`, `max_degree`, `clustering`, `num_components`,
`giant_comp_size`, `path_length`, `assortativity`, `opinion_std`, `modularity`
(10 total). **Columns at `t = 50`** (excluded from features to avoid data leakage):
`target_echo_chamber` (label), `opinion_polarization_t50` (regression target),
`num_communities_t50`, `modularity_q_t50`. **Identifiers**: `topology`, `sim_id`.

Simulation parameters: `N = 300`, `ε = 0.5`, `μ = 0.3`, average degree random in
`[4, 12]`, features at `t = 10`, label at `t = 50`, 500 simulations × 3 topologies
= **1500**. Hyperparameters selected via `GridSearchCV` (RF, SVR) and marginal
likelihood maximization (GPR).

### Authors

Saverio Medici · Stefano Micera — *Reti e sistemi complessi*, Politecnico di Torino.
