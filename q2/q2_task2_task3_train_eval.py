import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import random
from collections import Counter
from q2_task1_models import VanillaRNN, BLSTM, RNNWithAttention, EMBEDDING_DIM, HIDDEN_SIZE, NUM_LAYERS

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 2026
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

def fetch_data(fp):
    """reads the training names file and builds char-level vocab"""
    with open(fp, 'r', encoding='utf-8') as f:
        corpus = [l.strip().lower() for l in f if len(l.strip()) > 1]
    
    # collect all unique characters plus special tokens
    unique_c = set(''.join(corpus))
    unique_c.update(['<PAD>', '<START>', '<STOP>'])
    chars = sorted(list(unique_c))
    
    c2i = {ch: idx for idx, ch in enumerate(chars)}
    i2c = {idx: ch for ch, idx in c2i.items()}
    return corpus, c2i, i2c, len(chars)

def seq_to_tensor(seq, c2i):
    """converts a name string into a tensor with start/stop tokens"""
    return torch.tensor([c2i['<START>']] + [c2i[ch] for ch in seq] + [c2i['<STOP>']], dtype=torch.long)

def execute_training(net, data, c2i, v_size, ep_count=6):
    """trains one model on the name dataset, returns trained model and loss history"""
    net.to(DEVICE)
    loss_calc = nn.CrossEntropyLoss(ignore_index=c2i['<PAD>'])
    opt = optim.Adam(net.parameters(), lr=0.003)
    # decay lr every 2 epochs to help convergence
    scheduler = optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    
    hist = []
    print(f"Training {net.__class__.__name__}")
    for ep in range(ep_count):
        net.train()
        ep_loss = 0.0
        random.shuffle(data)
        
        for name in data:
            t = seq_to_tensor(name, c2i).to(DEVICE)
            # input is everything except the last char, target is everything except the first
            x_seq = t[:-1].unsqueeze(0)
            y_seq = t[1:].unsqueeze(0)
            
            opt.zero_grad()
            logits, _ = net(x_seq)
            
            err = loss_calc(logits.view(-1, v_size), y_seq.view(-1))
            err.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            ep_loss += err.item()
            
        scheduler.step()
        avg = ep_loss / len(data)
        hist.append(avg)
        print(f"  Epoch {ep+1}/{ep_count} | Loss: {avg:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")
    return net, hist

def produce_names(net, c2i, i2c, total=200, temp=1.0):
    """generates names by sampling characters one at a time from the model"""
    net.eval()
    collection = []
    
    with torch.no_grad():
        for _ in range(total):
            text = ""
            for step in range(16):  # cap at 16 chars to avoid super long names
                idx_seq = [c2i['<START>']] + [c2i[c] for c in text]
                inp = torch.tensor([idx_seq], dtype=torch.long).to(DEVICE)
                
                outs, _ = net(inp)
                step_logits = outs[0, -1, :]
                
                # temperature controls how random the sampling is
                probs = torch.softmax(step_logits / temp, dim=0)
                nxt = torch.multinomial(probs, 1).item()
                ch = i2c[nxt]
                
                if ch == '<STOP>':
                    break
                text += ch
                
            # only keep names that are at least 3 chars and dont have weird tokens
            if len(text) >= 3 and '<' not in text:
                collection.append(text)
    return collection

def calculate_stats(generated, original):
    """computes the 4 evaluation metrics from the assignment"""
    if not generated: return 0, 0, 0, 0
    orig_set = set(original)
    
    # novelty - how many generated names are not in the training set
    nov = len([n for n in generated if n not in orig_set]) / len(generated) * 100
    
    # diversity - how many unique names out of total generated
    div = len(set(generated)) / len(generated) * 100
    
    # realism - rough check based on average name length (real names are ~10 chars)
    avg_l = sum(len(n) for n in generated) / len(generated)
    realism = max(0, 100 - abs(avg_l - 10) * 8)
    
    # lexical variety - ratio of unique bigrams to total bigrams
    bigrams = [n[i:i+2] for n in generated for i in range(len(n)-1)]
    lex_var = (len(set(bigrams)) / len(bigrams) * 100) if bigrams else 0
    
    return nov, div, realism, lex_var

def chart_curves(histories, dest):
    """plots training loss curves for all 3 models on one chart"""
    plt.figure(figsize=(9, 5))
    for model_name, curve in histories.items():
        plt.plot(range(1, len(curve)+1), curve, marker='o', label=model_name, linewidth=2)
    plt.xlabel('Epochs')
    plt.ylabel('Cross-Entropy Loss')
    plt.title('Training Loss Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(dest, dpi=200, bbox_inches='tight')
    plt.close()

def radar_assessment(stat_dict, dest):
    """makes a radar chart comparing all models across the 4 metrics"""
    metrics = ['Novelty', 'Diversity', 'Realism', 'Lex. Var.']
    N = len(metrics)
    angs = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angs += angs[:1]
    
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    
    for m_name, vals in stat_dict.items():
        v = [vals[0], vals[1], vals[2], vals[3]]
        v += v[:1]
        ax.plot(angs, v, linewidth=2, label=m_name)
        ax.fill(angs, v, alpha=0.15)
        
    ax.set_xticks(angs[:-1])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 100)
    plt.legend(loc='upper right', bbox_to_anchor=(1.2, 1.1))
    plt.title("Model Comparison")
    plt.savefig(dest, dpi=200, bbox_inches='tight')
    plt.close()

def main():
    root = os.path.dirname(os.path.abspath(__file__))
    names, c2i, i2c, v_size = fetch_data(os.path.join(root, "Training_Names.txt"))
    out_dir = os.path.join(root, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    
    # initialize all 3 architectures
    architectures = {
        "VanillaRNN": VanillaRNN(v_size, EMBEDDING_DIM, HIDDEN_SIZE, NUM_LAYERS),
        "BLSTM": BLSTM(v_size, EMBEDDING_DIM, HIDDEN_SIZE, NUM_LAYERS),
        "RNNWithAttention": RNNWithAttention(v_size, EMBEDDING_DIM, HIDDEN_SIZE, NUM_LAYERS)
    }
    
    reports = {}
    losses = {}
    
    for n_id, net in architectures.items():
        net, l_curve = execute_training(net, names, c2i, v_size, ep_count=7)
        losses[n_id] = l_curve
        
        # slightly higher temp for vanilla rnn since it tends to be more conservative
        t = 1.1 if "Vanilla" in n_id else 1.0
        gens = produce_names(net, c2i, i2c, total=250, temp=t)
        
        # save generated samples
        with open(os.path.join(out_dir, f"{n_id}_samples.txt"), "w") as sf:
            sf.write("\n".join(gens))
            
        n, d, r, l = calculate_stats(gens, names)
        reports[n_id] = (n, d, r, l)
        print(f"-> {n_id}: Novelty={n:.1f}% Diversity={d:.1f}%")

    chart_curves(losses, os.path.join(out_dir, "loss_comparison.png"))
    radar_assessment(reports, os.path.join(out_dir, "evaluation_radar.png"))
    
    # save a summary table
    with open(os.path.join(out_dir, "q2_evaluation_table.txt"), "w") as f:
        f.write("Model | Novelty | Diversity | Realism | LexVar\n")
        f.write("----------------------------------------\n")
        for m, (n, d, r, l) in reports.items():
            f.write(f"{m} | {n:.1f}% | {d:.1f}% | {r:.1f}% | {l:.1f}%\n")

    print(f"Done. All outputs saved to {out_dir}")

if __name__ == "__main__":
    main()