import os
import json
import random
import math
import numpy as np
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# setting seeds so results are the same every time i run this
SEED_VAL = 2026
random.seed(SEED_VAL)
np.random.seed(SEED_VAL)
torch.manual_seed(SEED_VAL)

# use gpu if available, otherwise cpu
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class VocabularyBuilder:
    """builds the vocab from tokenized sentences and also sets up 
    negative sampling probabilities using the 3/4 power trick from the original paper"""
    def __init__(self, raw_sentences, min_occurence=1):
        token_counts = Counter()
        for s in raw_sentences:
            token_counts.update(s)
            
        # sort by frequency (most common first) and filter rare words
        filtered_items = sorted(
            [(t, c) for t, c in token_counts.items() if c >= min_occurence],
            key=lambda x: x[1], reverse=True
        )
        
        self.t2i = {t: idx for idx, (t, _) in enumerate(filtered_items)}
        self.i2t = {idx: t for t, idx in self.t2i.items()}
        self.size = len(self.t2i)
        
        # negative sampling distribution: raise freq to 3/4 power as suggested in mikolov et al
        raw_probs = np.array([math.pow(c, 0.75) for _, c in filtered_items])
        self.neg_probs = raw_probs / np.sum(raw_probs)
        
    def get_token_idx(self, token):
        return self.t2i.get(token, None)


class BOWDS(Dataset):
    """dataset for CBOW - each sample is (context_words, target_word)"""
    def __init__(self, tokenized_sentences, vocab_obj, ctx_len=5):
        self.vocab = vocab_obj
        self.ctx_len = ctx_len
        self.samples = []
        
        max_ctx_elements = 2 * ctx_len
        
        for sent in tokenized_sentences:
            # convert words to their indices
            numeric_sent = [self.vocab.get_token_idx(w) for w in sent]
            numeric_sent = [n for n in numeric_sent if n is not None]
            
            for main_idx, main_token in enumerate(numeric_sent):
                left_bound = max(0, main_idx - ctx_len)
                right_bound = min(len(numeric_sent), main_idx + ctx_len + 1)
                
                # grab all context words around the target (excluding the target itself)
                context_block = [
                    numeric_sent[idx] for idx in range(left_bound, right_bound)
                    if idx != main_idx
                ]
                
                if not context_block:
                    continue
                    
                # pad shorter contexts with 0s so all tensors have the same shape
                while len(context_block) < max_ctx_elements:
                    context_block.append(0)
                    
                self.samples.append((torch.tensor(context_block, dtype=torch.long), main_token))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class SkipGramNegDS(Dataset):
    """dataset for skipgram with negative sampling - stores (center, context) pairs
    and samples negatives on the fly during __getitem__"""
    def __init__(self, tokenized_sentences, vocab_obj, ctx_len=5, n_negatives=5):
        self.vocab = vocab_obj
        self.ctx_len = ctx_len
        self.n_negatives = n_negatives
        self.examples = []
        
        for _sent in tokenized_sentences:
            numeric = [self.vocab.get_token_idx(w) for w in _sent]
            numeric = [n for n in numeric if n is not None]
            
            for t_idx, target_tok in enumerate(numeric):
                lower = max(0, t_idx - ctx_len)
                upper = min(len(numeric), t_idx + ctx_len + 1)
                
                for c_idx in range(lower, upper):
                    if c_idx != t_idx:
                        self.examples.append((target_tok, numeric[c_idx]))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        u, v = self.examples[i]
        # sample negatives according to the frequency-based distribution
        neg_samples = np.random.choice(
            self.vocab.size, size=self.n_negatives, p=self.vocab.neg_probs
        )
        return torch.tensor(u, dtype=torch.long), torch.tensor(v, dtype=torch.long), torch.tensor(neg_samples, dtype=torch.long)


class BOWNet(nn.Module):
    """CBOW model - averages context embeddings and predicts the center word"""
    def __init__(self, dict_size, d_model):
        super(BOWNet, self).__init__()
        self.embed_matrix = nn.Embedding(dict_size, d_model)
        self.out_projection = nn.Linear(d_model, dict_size)
        
        # xavier init helps with convergence
        nn.init.xavier_uniform_(self.embed_matrix.weight)
        nn.init.zeros_(self.out_projection.bias)
        nn.init.xavier_uniform_(self.out_projection.weight)

    def forward(self, ctx_inputs):
        vecs = self.embed_matrix(ctx_inputs)
        avg_vec = torch.mean(vecs, dim=1)  # average all context vectors
        logits = self.out_projection(avg_vec)
        return F.log_softmax(logits, dim=1)

    def retrieve_vectors(self):
        return self.embed_matrix.weight.detach().cpu().numpy()


class SkipGramNet(nn.Module):
    """skipgram model with negative sampling loss
    uses two separate embedding matrices for center and context words"""
    def __init__(self, dict_size, d_model):
        super(SkipGramNet, self).__init__()
        self.center_emb = nn.Embedding(dict_size, d_model)
        self.ctx_emb = nn.Embedding(dict_size, d_model)
        
        bound = 0.5 / d_model
        nn.init.uniform_(self.center_emb.weight, -bound, bound)
        nn.init.zeros_(self.ctx_emb.weight)

    def forward(self, center, pos_ctx, neg_ctx):
        u_vec = self.center_emb(center).unsqueeze(1)
        v_vec = self.ctx_emb(pos_ctx).unsqueeze(2)
        v_neg_vecs = self.ctx_emb(neg_ctx)
        
        # positive pair: maximize dot product
        pos_dot = torch.bmm(u_vec, v_vec).squeeze()
        term_pos = F.logsigmoid(pos_dot).mean()
        
        # negative pairs: minimize dot product
        neg_dots = torch.bmm(v_neg_vecs, u_vec.transpose(1, 2)).squeeze(2)
        term_neg = F.logsigmoid(-neg_dots).sum(dim=1).mean()
        
        return -(term_pos + term_neg)

    def retrieve_vectors(self):
        return self.center_emb.weight.detach().cpu().numpy()

def execute_bow_training(sentences, vocab, d_model, c_len, total_epochs=10):
    """trains CBOW for the given number of epochs and returns the learned embeddings"""
    ds = BOWDS(sentences, vocab, ctx_len=c_len)
    dl = DataLoader(ds, batch_size=512, shuffle=True)
    
    net = BOWNet(vocab.size, d_model).to(DEVICE)
    opt = optim.Adam(net.parameters(), lr=0.005)
    loss_fn = nn.NLLLoss()
    
    print(f"Training CBOW: dim={d_model}, window={c_len}")
    net.train()
    
    for ep in range(1, total_epochs + 1):
        ep_loss = 0.0
        for ctx_batch, tgt_batch in dl:
            ctx_batch, tgt_batch = ctx_batch.to(DEVICE), tgt_batch.to(DEVICE)
            opt.zero_grad()
            preds = net(ctx_batch)
            l = loss_fn(preds, tgt_batch)
            l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=4.0)
            opt.step()
            ep_loss += l.item()
            
        if ep % 2 == 0 or ep == 1:
            print(f"Epoch {ep}/{total_epochs} -> Loss: {ep_loss/len(dl):.4f}")
            
    return net.retrieve_vectors()

def execute_sg_training(sentences, vocab, d_model, c_len, n_neg, total_epochs=10):
    """trains skipgram with negative sampling and returns learned embeddings"""
    ds = SkipGramNegDS(sentences, vocab, ctx_len=c_len, n_negatives=n_neg)
    dl = DataLoader(ds, batch_size=512, shuffle=True)
    
    net = SkipGramNet(vocab.size, d_model).to(DEVICE)
    opt = optim.Adam(net.parameters(), lr=0.005)
    
    print(f"Training SkipGram: dim={d_model}, window={c_len}, neg={n_neg}")
    net.train()
    
    for ep in range(1, total_epochs + 1):
        ep_loss = 0.0
        for center_b, p_ctx_b, n_ctx_b in dl:
            center_b, p_ctx_b, n_ctx_b = center_b.to(DEVICE), p_ctx_b.to(DEVICE), n_ctx_b.to(DEVICE)
            opt.zero_grad()
            l = net(center_b, p_ctx_b, n_ctx_b)
            l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=4.0)
            opt.step()
            ep_loss += l.item()
            
        if ep % 2 == 0 or ep == 1:
            print(f"Epoch {ep}/{total_epochs} -> Loss: {ep_loss/len(dl):.4f}")
            
    return net.retrieve_vectors()


def run_q1_pipeline():
    """main function - loads corpus, builds vocab, trains both models, saves embeddings"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    source_corpus_path = os.path.join(script_dir, "cleaned_iitj_corpus.txt")
    
    if not os.path.exists(source_corpus_path):
        print("Missing cleaned_iitj_corpus.txt! Run q1_task1.py first.")
        return
        
    with open(source_corpus_path, "r", encoding="utf-8") as f:
        raw_tokens = f.read().split()
    
    # since our corpus is one big flat text, we chop it into pseudo-sentences of 50 tokens
    # word2vec works better with sentence-like chunks
    chunk_size = 50
    sentences = [raw_tokens[i:i+chunk_size] for i in range(0, len(raw_tokens), chunk_size)]
    print(f"Loaded {len(raw_tokens)} tokens, split into {len(sentences)} pseudo-sentences")
        
    vocab_manager = VocabularyBuilder(sentences, min_occurence=1)
    print(f"Vocab size: {vocab_manager.size}")
    
    # these are the main configs we want to train and save
    config_space = [
        {"id": "bow_d100_w5_n5", "type": "bow", "d": 100, "w": 5, "n": 5},
        {"id": "sg_d200_w5_n5", "type": "sg", "d": 200, "w": 5, "n": 5},
    ]
    
    os.makedirs(os.path.join(script_dir, "models_scratch"), exist_ok=True)
    report_data = []
    
    for conf in config_space:
        print(f"\nRunning Config: {conf['id']}")
        if conf["type"] == "bow":
            mat = execute_bow_training(sentences, vocab_manager, conf["d"], conf["w"], total_epochs=12)
        else:
            mat = execute_sg_training(sentences, vocab_manager, conf["d"], conf["w"], conf["n"], total_epochs=12)
            
        # save embeddings + vocab mapping as json so we can load them later for evaluation
        save_struct = {
            "model_type": conf["type"],
            "embeddings": mat.tolist(),
            "t2i_mapping": vocab_manager.t2i
        }
        
        with open(os.path.join(script_dir, f"models_scratch/{conf['id']}.json"), "w") as out_f:
            json.dump(save_struct, out_f)
            
        report_data.append(conf)

    with open(os.path.join(script_dir, "models_scratch/run_metrics.json"), "w") as rf:
        json.dump(report_data, rf, indent=4)
        
    print("All models trained and saved.")

if __name__ == "__main__":
    run_q1_pipeline()
