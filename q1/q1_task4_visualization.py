import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# words we want to check neighbors for
TARGETS = ["research", "student", "phd", "examination"]

# analogy tests: A : B :: C : ? (computed as B - A + C)
ANALOGY_TESTS = [
    ("ug", "btech", "pg", "mtech"),
    ("faculty", "research", "student", "coursework"),
    ("summer", "may", "winter", "december"),
    ("academic", "semester", "institute", "department"),
    ("admission", "ug", "fellowship", "phd")
]

# grouping words by category for the scatter plot colors
CATEGORIES = {
    "Degree":   ["phd", "mtech", "mba", "ug", "pg", "btech", "msc"],
    "Role":     ["student", "faculty", "professor", "researcher", "candidate"],
    "Study":    ["research", "coursework", "thesis", "exam", "semester", "grade"],
    "Admin":    ["admission", "registration", "institute", "department", "committee"],
    "Work":     ["project", "proposal", "presentation", "defense", "abstract"],
}

COLORS = {"Degree": "red", "Role": "blue", "Study": "green", "Admin": "purple", "Work": "orange", "Uncategorized": "gray"}

class VectorAPI:
    """helper class to load saved embeddings and do similarity/analogy queries"""
    def __init__(self, json_path):
        with open(json_path, 'r') as f:
            data = json.load(f)
        self.type = data["model_type"]
        self.mat = np.array(data["embeddings"], dtype=np.float32)
        self.t2i = data["t2i_mapping"]
        self.i2t = {v: k for k, v in self.t2i.items()}
        
        # pre-normalize so cosine similarity is just a dot product
        n = np.linalg.norm(self.mat, axis=1, keepdims=True)
        n[n == 0] = 1e-10
        self.normed_mat = self.mat / n

    def get_vec(self, w):
        if w in self.t2i:
            return self.normed_mat[self.t2i[w]]
        return None

    def top_k(self, positive, negative=None, k=5):
        """find most similar words using vector arithmetic"""
        if negative is None: negative = []
        if isinstance(positive, str): positive = [positive]
        
        q = np.zeros(self.mat.shape[1], dtype=np.float32)
        ignore = set()
        
        for w in positive:
            v = self.get_vec(w)
            if v is not None:
                q += v
                ignore.add(self.t2i[w])
                
        for w in negative:
            v = self.get_vec(w)
            if v is not None:
                q -= v
                ignore.add(self.t2i[w])
                
        q_norm = np.linalg.norm(q)
        if q_norm == 0:
            return []
        q = q / q_norm
        
        sims = self.normed_mat @ q
        ranks = np.argsort(sims)[::-1]
        
        res = []
        for idx in ranks:
            if idx in ignore: continue
            res.append((self.i2t[idx], sims[idx]))
            if len(res) >= k: break
        return res

def fetch_plot_words(api):
    """picks which words to include in the 2d plot - our category words + some frequent ones"""
    selected_words = []
    cat_map = {}
    for c, words in CATEGORIES.items():
        for w in words:
            if w in api.t2i and w not in selected_words:
                selected_words.append(w)
                cat_map[w] = c
                
    # some of the most frequent words as background context
    freq_words = list(api.t2i.keys())[:90]
    for w in freq_words:
        if w not in selected_words:
            selected_words.append(w)
            cat_map[w] = "Uncategorized"
    return selected_words, cat_map

def scatter_2d(points, words, cmap, title, out_file):
    """makes the 2d scatter plot with color-coded categories"""
    fig, ax = plt.subplots(figsize=(12, 8))
    for i, w in enumerate(words):
        c_name = cmap.get(w, "Uncategorized")
        ax.scatter(points[i, 0], points[i, 1], c=COLORS[c_name], 
                   label=c_name if c_name not in ax.get_legend_handles_labels()[1] else "", 
                   s=45, alpha=0.9, edgecolors='none')
        ax.text(points[i, 0]+0.01, points[i, 1]+0.01, w, fontsize=8, alpha=0.7)
    
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='best')
    ax.set_title(title)
    plt.savefig(out_file, dpi=200, bbox_inches='tight')
    plt.close()

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "models_scratch")
    out_dir = os.path.join(base_dir, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    
    results_f = open(os.path.join(out_dir, "semantic_eval_report.txt"), "w")
    
    for fn in ["bow_d100_w5_n5.json", "sg_d200_w5_n5.json"]:
        path = os.path.join(models_dir, fn)
        if not os.path.exists(path):
            print(f"Skipping {fn}, not found.")
            continue
            
        api = VectorAPI(path)
        log = f"\nEvaluating Model: {fn} ({api.type})\n"
        print(log.strip())
        results_f.write(log)
        
        # nearest neighbors for the 4 required target words
        for trg in TARGETS:
            nn_str = f"Top 5 neighbors for '{trg}':\n"
            ans = api.top_k(trg, k=5)
            for rank, (w, s) in enumerate(ans):
                nn_str += f"  {rank+1}. {w} ({s:.3f})\n"
            print(nn_str.strip())
            results_f.write(nn_str)
            
        # analogy testing
        results_f.write("\nAnalogy Testing:\n")
        print("\nAnalogy Testing:")
        for (a, b, c, _) in ANALOGY_TESTS:
            out = api.top_k(positive=[b, c], negative=[a], k=3)
            pairs = [f"{w}({s:.2f})" for w, s in out]
            txt = f"[{b} - {a} + {c}] => {', '.join(pairs)}\n"
            print(txt.strip())
            results_f.write(txt)
            
        # PCA and t-SNE projections
        w_list, cmap = fetch_plot_words(api)
        vecs = np.array([api.get_vec(w) for w in w_list])
        
        if len(w_list) > 10:
            pca_proj = PCA(n_components=2).fit_transform(vecs)
            scatter_2d(pca_proj, w_list, cmap, f"PCA Projection - {api.type.upper()}", 
                       os.path.join(out_dir, f"pca_{api.type}.png"))
                       
            tsne_proj = TSNE(n_components=2, perplexity=min(30, len(w_list)//3), random_state=123).fit_transform(vecs)
            scatter_2d(tsne_proj, w_list, cmap, f"t-SNE Projection - {api.type.upper()}", 
                       os.path.join(out_dir, f"tsne_{api.type}.png"))
                       
    results_f.close()
    print("Done. Check the outputs folder for plots and reports.")

if __name__ == "__main__":
    main()