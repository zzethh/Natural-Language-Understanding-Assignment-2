import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from q1_task2_scratch import VocabularyBuilder, BOWDS, SkipGramNegDS, BOWNet, SkipGramNet, DEVICE

def get_final_loss(loader, net, opt, is_bow=True):
    """runs one epoch and returns the average loss"""
    net.train()
    total_loss = 0.0
    for batch in loader:
        opt.zero_grad()
        if is_bow:
            ctx, tgt = batch[0].to(DEVICE), batch[1].to(DEVICE)
            preds = net(ctx)
            loss = nn.NLLLoss()(preds, tgt)
        else:
            cen, p_ctx, n_ctx = batch[0].to(DEVICE), batch[1].to(DEVICE), batch[2].to(DEVICE)
            loss = net(cen, p_ctx, n_ctx)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), max_norm=4.0)
        opt.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def run_experiments():
    """grid search over embedding dim, window size, and negative samples
    as required by the assignment to show how each hyperparameter affects training"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    corpus_path = os.path.join(script_dir, "cleaned_iitj_corpus.txt")
    with open(corpus_path, "r", encoding="utf-8") as f:
        raw_tokens = f.read().split()
        
    # same chunking as the main training script
    chunk_size = 50
    sentences = [raw_tokens[i:i+chunk_size] for i in range(0, len(raw_tokens), chunk_size)]
    vocab = VocabularyBuilder(sentences, min_occurence=1)
    
    # hyperparameter values to try
    dims = [50, 100]
    windows = [2, 5]
    negatives = [5, 10]
    
    print("Running CBOW experiments...")
    cbow_table = []
    for d in dims:
        for w in windows:
            ds = BOWDS(sentences, vocab, ctx_len=w)
            loader = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True)
            net = BOWNet(vocab.size, d).to(DEVICE)
            opt = optim.Adam(net.parameters(), lr=0.01)
            # train for 2 epochs just to get the loss trend
            for _ in range(2):
                l = get_final_loss(loader, net, opt, is_bow=True)
            cbow_table.append(f"{d} \t| {w} \t| {l:.4f}")
            print(f"CBOW d={d} w={w} -> loss={l:.4f}")

    print("Running SGNS experiments...")
    sgns_table = []
    for d in dims:
        for w in windows:
            for n in negatives:
                ds = SkipGramNegDS(sentences, vocab, ctx_len=w, n_negatives=n)
                loader = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True)
                net = SkipGramNet(vocab.size, d).to(DEVICE)
                opt = optim.Adam(net.parameters(), lr=0.01)
                for _ in range(2):
                    l = get_final_loss(loader, net, opt, is_bow=False)
                sgns_table.append(f"{d} \t| {w} \t| {n} \t| {l:.4f}")
                print(f"SGNS d={d} w={w} n={n} -> loss={l:.4f}")

    # save results to a text file for the report
    out_path = os.path.join(script_dir, "outputs", "hyperparam_results.txt")
    with open(out_path, "w") as f:
        f.write("CBOW Metrics\nDim | Win | Loss\n")
        f.write("\n".join(cbow_table))
        f.write("\n\nSGNS Metrics\nDim | Win | Neg | Loss\n")
        f.write("\n".join(sgns_table))

if __name__ == "__main__":
    run_experiments()
