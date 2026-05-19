import pandas as pd
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm
from simulation import create_network, compute_features, check_echo_chamber, run_step

def generate():
    random.seed(42)
    np.random.seed(42)
    
    N_NODES, T_EXTRACT, MAX_STEPS = 300, 10, 50
    SIMS_PER_TOPO, EPSILON, MU = 500, 0.5, 0.3
    
    dataset = []
    
    for topo in ['ER', 'WS', 'BA']:
        print(f"Generazione simulazioni {topo}...")
        for i in tqdm(range(SIMS_PER_TOPO)):
            G = create_network(N_NODES, topo, random.randint(4, 12))
            
            for _ in range(T_EXTRACT): run_step(G, EPSILON, MU)
            
            row = compute_features(G)
            row.update({'topology': topo, 'sim_id': f"{topo}_{i}"})
            
            for _ in range(T_EXTRACT, MAX_STEPS): run_step(G, EPSILON, MU)
            
            row['target_echo_chamber'] = int(check_echo_chamber(G, EPSILON))
            dataset.append(row)

    out_dir = Path("../data")
    out_dir.mkdir(exist_ok=True)
    pd.DataFrame(dataset).to_csv(out_dir / "dataset.csv", index=False)
    print("Dataset generato e salvato in data/dataset.csv")

if __name__ == "__main__":
    generate()