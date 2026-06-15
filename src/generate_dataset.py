import random
import csv
import time
import numpy as np
from pathlib import Path
from tqdm import tqdm
from simulation import (
    create_network,
    compute_features,
    detect_echo_chamber,
    run_step,
)


def generate():
    random.seed(42)
    np.random.seed(42)

    N_NODES, T_EXTRACT, MAX_STEPS = 300, 10, 50
    SIMS_PER_TOPO, EPSILON, MU = 500, 0.5, 0.3

    out_dir = Path("../data")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "dataset.csv"

    # Scrittura INCREMENTALE: il file e' aperto una sola volta e ogni riga viene
    # scritta e flushata subito su disco, cosi' un run interrotto durante la notte
    # non perde le simulazioni gia' completate (un riavvio pero' riparte da zero).
    f = None
    writer = None
    t0 = time.time()
    done = 0
    total = 3 * SIMS_PER_TOPO

    for topo in ['ER', 'WS', 'BA']:
        print(f"Generazione simulazioni {topo}...", flush=True)
        for i in tqdm(range(SIMS_PER_TOPO)):
            G = create_network(N_NODES, topo, random.randint(4, 12))

            for _ in range(T_EXTRACT): run_step(G, EPSILON, MU)

            # Feature topologiche a t=10 (include la modularita' via Girvan-Newman).
            row = compute_features(G)
            row.update({'topology': topo, 'sim_id': f"{topo}_{i}"})

            for _ in range(T_EXTRACT, MAX_STEPS): run_step(G, EPSILON, MU)

            # Etichetta echo chamber a t=50 via Girvan-Newman + modularita' Q.
            is_ec, n_comm, q_t50 = detect_echo_chamber(G, EPSILON)
            row['target_echo_chamber'] = is_ec
            row['num_communities_t50'] = n_comm
            row['modularity_q_t50'] = q_t50

            # Target continuo del surrogato: polarizzazione finale (std opinioni a t=50).
            opinions_t50 = [data['opinion'] for _, data in G.nodes(data=True)]
            row['opinion_polarization_t50'] = float(np.std(opinions_t50))

            if writer is None:
                f = open(out_path, 'w', newline='', encoding='utf-8')
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                writer.writeheader()
            writer.writerow(row)
            f.flush()

            done += 1
            if done % 50 == 0:
                el = time.time() - t0
                eta = el / done * (total - done)
                print(f"  [{done}/{total}] trascorso {el/3600:.2f} h, ETA {eta/3600:.2f} h", flush=True)

    if f:
        f.close()
    print(f"Dataset generato: {done} righe salvate in data/dataset.csv "
          f"({(time.time()-t0)/3600:.2f} h)", flush=True)


if __name__ == "__main__":
    generate()
