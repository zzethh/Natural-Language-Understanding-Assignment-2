import os
from gensim.models import Word2Vec

def train_and_save_models():
    # Figuring out where we are so we can load the text file we made in Task 1
    script_dir = os.path.dirname(os.path.abspath(__file__))
    corpus_path = os.path.join(script_dir, "cleaned_iitj_corpus.txt")
    
    # check to make sure the file is actually there
    if not os.path.exists(corpus_path):
        print("Uh oh, couldn't find the cleaned corpus! Make sure Task 1 ran successfully.")
        return

    # Reading the text
    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()
        
    # Word2Vec expects a list of sentences, and each sentence should be a list of tokens.
    # Since we stripped all punctuation in Task 1, we basically just have one giant document.
    # We'll pass it as a single "sentence" list. 
    sentences = [text.split()]
    # HYPERPARAMETERS TO EXPERIMENT WITH
    emb_dim = 100        # Embedding dimension 
    window_size = 5      # Context window size 
    neg_samples = 5      # Number of negative samples 
    
    print(f"Training with: Dimension={emb_dim}, Window={window_size}, Negative Samples={neg_samples}")
    
    # 1. Continuous Bag of Words (CBOW)
    print("\nTraining CBOW model...")
    # sg=0 explicitly tells gensim to use CBOW
    # min_count=1 ensures we don't drop any rare words since our corpus might be small
    cbow_model = Word2Vec(sentences=sentences, vector_size=emb_dim, window=window_size, 
                          negative=neg_samples, sg=0, min_count=1, workers=4)
    
    cbow_path = os.path.join(script_dir, "models", "cbow_model.model")
    cbow_model.save(cbow_path)
    print(f"CBOW model saved to {cbow_path}")

    # 2. Skip-gram with Negative Sampling
    print("\nTraining Skip-gram model...")
    # sg=1 explicitly tells gensim to use Skip-gram
    sg_model = Word2Vec(sentences=sentences, vector_size=emb_dim, window=window_size, 
                        negative=neg_samples, sg=1, min_count=1, workers=4)
    
    sg_path = os.path.join(script_dir, "models", "skipgram_model.model")
    sg_model.save(sg_path)
    print(f"Skip-gram model saved to {sg_path}")

if __name__ == "__main__":
    train_and_save_models()