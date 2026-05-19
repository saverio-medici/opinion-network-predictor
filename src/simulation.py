import networkx as nx
import numpy as np
import random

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

def compute_features(G):
    degrees = [d for _, d in G.degree()]
    opinions = [data['opinion'] for _, data in G.nodes(data=True)]
    components = list(nx.connected_components(G))
    largest_cc = max(components, key=len) if components else []
    
    path_len = nx.average_shortest_path_length(G.subgraph(largest_cc)) if len(largest_cc) > 1 else 0.0

    return {
        'avg_degree': np.mean(degrees) if degrees else 0,
        'std_degree': np.std(degrees) if degrees else 0,
        'max_degree': np.max(degrees) if degrees else 0,
        'clustering': nx.average_clustering(G),
        'num_components': len(components),
        'giant_comp_size': len(largest_cc) / len(G) if len(G) > 0 else 0,
        'path_length': path_len,
        'assortativity': nx.numeric_assortativity_coefficient(G, 'opinion') or 0.0,
        'opinion_std': np.std(opinions) if opinions else 0
    }

def check_echo_chamber(G, epsilon, threshold=0.90):
    components = list(nx.connected_components(G))
    
    if len(components) <= 1:
        return False

    valid_comps = [c for c in components if len(c) > 1]
    if not valid_comps: return False

    total_valid = sum(len(c) for c in valid_comps)
    cohesive_nodes = 0
    
    for comp in valid_comps:
        ops = [G.nodes[n]['opinion'] for n in comp]
        if (max(ops) - min(ops)) <= epsilon:
            cohesive_nodes += len(comp)

    return (cohesive_nodes / total_valid) >= threshold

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