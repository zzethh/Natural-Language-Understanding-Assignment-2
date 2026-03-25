import os
import json
import numpy as np
from gensim.models import Word2Vec

def cosine_similarity(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)

def top_k_similar(embeddings, word2idx, idx2word, target_word, k=5):
    if target_word not in word2idx:
        return []
    target_idx = word2idx[target_word]
    target_vec = np.array(embeddings[target_idx])
    
    similarities = []
    for i, vec in enumerate(embeddings):
        if i == target_idx:
            continue
        sim = cosine_similarity(target_vec, np.array(vec))
        similarities.append((idx2word[str(i)], sim))
        
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:k]

def analogy(embeddings, word2idx, idx2word, w1, w2, w3, k=1):
    # w1 : w2 :: w3 : ? => w2 - w1 + w3
    if w1 not in word2idx or w2 not in word2idx or w3 not in word2idx:
        return []
    
    v1 = np.array(embeddings[word2idx[w1]])
    v2 = np.array(embeddings[word2idx[w2]])
    v3 = np.array(embeddings[word2idx[w3]])
    
    target_vec = v2 - v1 + v3
    
    similarities = []
    for i, vec in enumerate(embeddings):
        word = idx2word[str(i)]
        if word in [w1, w2, w3]:
            continue
        sim = cosine_similarity(target_vec, np.array(vec))
        similarities.append((word, sim))
        
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:k]

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Gensim models
    print("Loading Gensim models...")
    gensim_cbow = Word2Vec.load(os.path.join(script_dir, "models", "cbow_model.model"))
    gensim_sg = Word2Vec.load(os.path.join(script_dir, "models", "skipgram_model.model"))
    
    # Scratch models
    print("Loading Custom (Scratch) models...")
    try:
        with open(os.path.join(script_dir, "models", "cbow_scratch.json"), "r") as f:
            cbow_scratch = json.load(f)
        with open(os.path.join(script_dir, "models", "sgns_scratch.json"), "r") as f:
            sgns_scratch = json.load(f)
    except FileNotFoundError:
        print("Custom models not found. Run q1_task2_scratch.py first.")
        return

    words_to_test = ["research", "student", "phd", "examination"]
    
    out_lines = []
    out_lines.append("Nearest neighbors comparison:")
    
    for word in words_to_test:
        out_lines.append(f"\nTarget Word: '{word}'")
        
        # Gensim CBOW
        if word in gensim_cbow.wv:
            out_lines.append(f"  Gensim CBOW: {[w for w, _ in gensim_cbow.wv.most_similar(word, topn=5)]}")
        # Gensim SG
        if word in gensim_sg.wv:
            out_lines.append(f"  Gensim SG  : {[w for w, _ in gensim_sg.wv.most_similar(word, topn=5)]}")
            
        # Scratch CBOW
        cbow_sims = top_k_similar(cbow_scratch['embeddings'], cbow_scratch['word2idx'], cbow_scratch['idx2word'], word)
        out_lines.append(f"  Custom CBOW: {[w for w, _ in cbow_sims]}")
        
        # Scratch SG
        sgns_sims = top_k_similar(sgns_scratch['embeddings'], sgns_scratch['word2idx'], sgns_scratch['idx2word'], word)
        out_lines.append(f"  Custom SG  : {[w for w, _ in sgns_sims]}")

    out_lines.append("\nAnalogy comparison:")
    
    analogies = [
        ("ug", "btech", "pg"),
        ("faculty", "teaching", "student"),
        ("program", "research", "degree")
    ]
    
    for w1, w2, w3 in analogies:
        out_lines.append(f"\nAnalogy: {w1} : {w2} :: {w3} : ?")
        
        try:
            out_lines.append(f"  Gensim CBOW: {gensim_cbow.wv.most_similar(positive=[w2, w3], negative=[w1], topn=1)}")
        except KeyError: out_lines.append("  Gensim CBOW: Vocabulary Error")
        try:
            out_lines.append(f"  Gensim SG  : {gensim_sg.wv.most_similar(positive=[w2, w3], negative=[w1], topn=1)}")
        except KeyError: out_lines.append("  Gensim SG  : Vocabulary Error")
        
        cbow_ana = analogy(cbow_scratch['embeddings'], cbow_scratch['word2idx'], cbow_scratch['idx2word'], w1, w2, w3)
        out_lines.append(f"  Custom CBOW: {cbow_ana}")
        
        sgns_ana = analogy(sgns_scratch['embeddings'], sgns_scratch['word2idx'], sgns_scratch['idx2word'], w1, w2, w3)
        out_lines.append(f"  Custom SG  : {sgns_ana}")

    for line in out_lines:
        print(line)
        
    with open(os.path.join(script_dir, "outputs", "q1_task3_result.txt"), "w") as f:
        f.write("\n".join(out_lines))
    print("\nResults saved to outputs/q1_task3_result.txt")

if __name__ == "__main__":
    main()
