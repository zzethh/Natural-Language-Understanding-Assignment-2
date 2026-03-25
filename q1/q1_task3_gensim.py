import os
from gensim.models import Word2Vec

def load_and_analyze_models():
    # Setting up paths to grab the models we trained in Task 2
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cbow_path = os.path.join(script_dir, "models", "cbow_model.model")
    sg_path = os.path.join(script_dir, "models", "skipgram_model.model")
    
    # sanity check to make sure the models actually exist before we try loading them
    if not os.path.exists(cbow_path) or not os.path.exists(sg_path):
        print("Error: Models not found! Make sure to run Task 2 first.")
        return
        
    print("Loading models into memory...")
    cbow_model = Word2Vec.load(cbow_path)
    sg_model = Word2Vec.load(sg_path)
    print("Models loaded successfully!\n")
    
    # The assignment explicitly asks for these 4 words
    target_words = ["research", "student", "phd", "examination"]
    print("Semantic analysis (cosine similarity):")
    
    for word in target_words:
        print(f"\nTarget Word: '{word}'")
        
        # 1. Checking CBOW
        if word in cbow_model.wv.key_to_index:
            cbow_similar = cbow_model.wv.most_similar(word, topn=5)
            print("CBOW Top 5:")
            for sim_word, score in cbow_similar:
                print(f"  {sim_word} (score: {score:.4f})")
        else:
            print(f"CBOW: '{word}' is not in the vocabulary.")
            
        # 2. Checking Skip-gram
        if word in sg_model.wv.key_to_index:
            sg_similar = sg_model.wv.most_similar(word, topn=5)
            print("Skip-gram Top 5:")
            for sim_word, score in sg_similar:
                print(f"  {sim_word} (score: {score:.4f})")
        else:
            print(f"Skip-gram: '{word}' is not in the vocabulary.")

    # Analogy experiments
    print("Analogy experiments (Gensim only):")
    
    analogies = [
        ("ug", "btech", "pg"),
        ("faculty", "teaching", "student"),
        ("program", "research", "degree")
    ]
    
    for w1, w2, w3 in analogies:
        print(f"\nAnalogy: {w1} : {w2} :: {w3} : ?")
        try:
            print(f"  CBOW: {cbow_model.wv.most_similar(positive=[w2, w3], negative=[w1], topn=1)}")
        except KeyError:
            print("  CBOW: Vocabulary Error")
        try:
            print(f"  SG  : {sg_model.wv.most_similar(positive=[w2, w3], negative=[w1], topn=1)}")
        except KeyError:
            print("  SG  : Vocabulary Error")

if __name__ == "__main__":
    load_and_analyze_models()