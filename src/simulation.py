import networkx as nx
import numpy as np
import random
from itertools import islice
from networkx.algorithms.community import girvan_newman, modularity

# Numero massimo di livelli di partizione esplorati da Girvan-Newman.
# GN ha costo O(m^2 n): si limita l'esplorazione per contenere il costo.
GN_MAX_LEVELS = 6


def create_network(n, topo_type, avg_degree):
    if topo_type == "ER":
        G = nx.erdos_renyi_graph(n, avg_degree / (n - 1))
    elif topo_type == "WS":
        k = int(avg_degree) + (avg_degree % 2)
        G = nx.watts_strogatz_graph(n, k, random.uniform(0.05, 0.5))
    elif topo_type == "BA":
        G = nx.barabasi_albert_graph(n, max(1, int(avg_degree / 2)))
    else:
        raise ValueError("Topologia non supportata")

    for node in G.nodes:
        G.nodes[node]['opinion'] = random.uniform(-1.0, 1.0)
    return G


def community_partition(G, max_levels=GN_MAX_LEVELS):
    """Community detection con l'algoritmo di Girvan-Newman (Parte 4).

    Rimuove progressivamente gli archi a edge-betweenness massima e tiene la
    partizione a modularita' Q massima fra i primi `max_levels` livelli. Per un
    grafo gia' disconnesso la partizione di partenza di Girvan-Newman coincide
    con le componenti connesse (non esistono archi inter-comunita' da rimuovere):
    in quel caso la si restituisce direttamente. Ritorna (partizione, Q).
    """
    base = [set(c) for c in nx.connected_components(G)] # componenti connesse del grafo
    if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
        return base, 0.0

    n = G.number_of_nodes()
    largest = max(len(c) for c in base) # componente connessa più grande
    # Grafo gia' frammentato: la partizione GN di partenza sono le componenti connesse.
    if len(base) > 1 and largest <= 0.5 * n:
        return base, modularity(G, base)

    best_part = base
    best_Q = modularity(G, base) if len(base) > 1 else -1.0
    for communities in islice(girvan_newman(G), max_levels): # grafo diviso in 7 comunità al massimo
        part = [set(c) for c in communities] # dice a quale gruppo appartiene il signolo nodo
        Q = modularity(G, part)
        if Q > best_Q:
            best_Q, best_part = Q, part
    return best_part, best_Q


def compute_features(G, with_modularity=True):
    degrees = [d for _, d in G.degree()]
    opinions = [data['opinion'] for _, data in G.nodes(data=True)]
    components = list(nx.connected_components(G))
    largest_cc = max(components, key=len) if components else []

    # Calcolata sul sottografo della componente gigante (connesso per costruzione):
    # e' sempre definita quando la gigante ha almeno 2 nodi.
    path_len = nx.average_shortest_path_length(G.subgraph(largest_cc)) if len(largest_cc) > 1 else 0.0

    # L'assortativita' e' indefinita (NaN) se la varianza delle opinioni sugli
    # endpoint degli archi e' nulla (consenso): NaN e' truthy, quindi un semplice
    # `or 0.0` non lo intercetterebbe.
    assort = nx.numeric_assortativity_coefficient(G, 'opinion') if G.number_of_edges() > 0 else 0.0
    if assort is None or np.isnan(assort):
        assort = 0.0

    # Modularita' della struttura in comunita' a t=10 (Girvan-Newman, feature Parte 4).
    modularity_q = community_partition(G)[1] if with_modularity else 0.0

    return {
        'avg_degree': np.mean(degrees) if degrees else 0,
        'std_degree': np.std(degrees) if degrees else 0,
        'max_degree': np.max(degrees) if degrees else 0,
        'clustering': nx.average_clustering(G),
        'num_components': len(components),
        'giant_comp_size': len(largest_cc) / len(G) if len(G) > 0 else 0,
        'path_length': path_len,
        'assortativity': assort,
        'opinion_std': np.std(opinions) if opinions else 0,
        'modularity': modularity_q,
    }


def detect_echo_chamber(G, epsilon, threshold=0.90):
    """Rilevazione delle echo chamber via Girvan-Newman + modularita' (Parte 4).

    Una rete e' frammentata in echo chamber se la partizione in comunita' soddisfa
    DUE condizioni:
      1. coerenza interna: ciascuna comunita' (size > 1) ha spread di opinione <= epsilon
         per almeno una frazione `threshold` dei nodi;
      2. separazione fra comunita': le opinioni MEDIE di almeno due comunita' distano
         piu' di epsilon (le camere sono in disaccordo, non un unico consenso).

    La condizione 2 e' essenziale: la community detection spezza SEMPRE il grafo, ma
    senza disaccordo fra i gruppi si tratta di consenso, non di echo chamber.

    Ritorna (is_echo_chamber: int, num_communities: int, modularity_Q: float).
    """
    communities, Q = community_partition(G)

    valid = [c for c in communities if len(c) > 1]
    if len(valid) < 2:
        return 0, len(communities), Q

    means = [np.mean([G.nodes[n]['opinion'] for n in c]) for c in valid]
    if (max(means) - min(means)) <= epsilon:        # comunita' d'accordo -> consenso
        return 0, len(communities), Q

    total_valid = sum(len(c) for c in valid)
    cohesive_nodes = 0
    for comp in valid:
        ops = [G.nodes[node]['opinion'] for node in comp]
        if (max(ops) - min(ops)) <= epsilon:
            cohesive_nodes += len(comp)

    is_ec = int((cohesive_nodes / total_valid) >= threshold)
    return is_ec, len(communities), Q


def run_step(G, epsilon, mu):
    edges = list(G.edges())
    random.shuffle(edges)
    nodes = list(G.nodes())

    for u, v in edges:
        if not G.has_edge(u, v): continue

        op_u, op_v = G.nodes[u]['opinion'], G.nodes[v]['opinion']

        if abs(op_u - op_v) > epsilon:
            G.remove_edge(u, v)

            neighbors_u = set(G.neighbors(u))
            fof = {n for neigh in neighbors_u for n in G.neighbors(neigh)} - neighbors_u - {u}

            found = False
            for w in random.sample(list(fof), len(fof)):
                if abs(G.nodes[u]['opinion'] - G.nodes[w]['opinion']) <= epsilon:
                    G.add_edge(u, w)
                    found = True
                    break

            if not found:
                for w in random.sample(nodes, min(5, len(nodes))):
                    if w != u and not G.has_edge(u, w) and abs(G.nodes[u]['opinion'] - G.nodes[w]['opinion']) <= epsilon:
                        G.add_edge(u, w)
                        break
        else:
            G.nodes[u]['opinion'] += mu * (op_v - op_u)
            G.nodes[v]['opinion'] += mu * (op_u - op_v)
