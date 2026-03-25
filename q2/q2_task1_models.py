import torch
import torch.nn as nn
import torch.nn.functional as F

# keeping these constant across all models 
EMBEDDING_DIM = 64
HIDDEN_SIZE = 256
NUM_LAYERS = 2

class VanillaRNN(nn.Module):
    """basic character-level RNN for name generation
    maps char indices -> embeddings -> RNN layers -> output logits"""
    def __init__(self, vocab_dim, d_emb, d_hidden, n_layers):
        super(VanillaRNN, self).__init__()
        self.d_hidden = d_hidden
        self.n_layers = n_layers
        
        self.embedding = nn.Embedding(vocab_dim, d_emb, padding_idx=0)
        self.dropout1 = nn.Dropout(0.5)
        self.rnn_blocks = nn.RNN(d_emb, d_hidden, num_layers=n_layers, batch_first=True, dropout=0.5)
        self.classifier = nn.Linear(d_hidden, vocab_dim)
        
    def forward(self, char_seqs, prev_states=None):
        encoded = self.dropout1(self.embedding(char_seqs))
        hidden_seq, final_states = self.rnn_blocks(encoded, prev_states)
        logits = self.classifier(hidden_seq)
        return logits, final_states
        
    def get_initial_states(self, b_size, device):
        return torch.zeros(self.n_layers, b_size, self.d_hidden, device=device)

class BLSTM(nn.Module):
    """LSTM version for character generation.
    using unidirectional LSTM here because bidirectional would leak future chars
    during generation which causes the model to just repeat the same thing.
    added LayerNorm for training stability instead."""
    def __init__(self, vocab_dim, d_emb, d_hidden, n_layers):
        super(BLSTM, self).__init__()
        self.d_hidden = d_hidden
        self.n_layers = n_layers
        
        self.embedding = nn.Embedding(vocab_dim, d_emb, padding_idx=0)
        self.dropout = nn.Dropout(0.5)
        self.lstm_blocks = nn.LSTM(d_emb, d_hidden, num_layers=n_layers, batch_first=True, dropout=0.5)
        self.norm = nn.LayerNorm(d_hidden)
        self.classifier = nn.Linear(d_hidden, vocab_dim)
        
    def forward(self, char_seqs, prev_states=None):
        x = self.dropout(self.embedding(char_seqs))
        out_seq, new_states = self.lstm_blocks(x, prev_states)
        out_seq = self.dropout(self.norm(out_seq))
        logits = self.classifier(out_seq)
        return logits, new_states
        
    def get_initial_states(self, b_size, device):
        h = torch.zeros(self.n_layers, b_size, self.d_hidden, device=device)
        c = torch.zeros(self.n_layers, b_size, self.d_hidden, device=device)
        return (h, c)


class CausalDotAttention(nn.Module):
    """additive attention that only looks at past timesteps (causal masking)
    so the model cant cheat by looking at future characters"""
    def __init__(self, size):
        super(CausalDotAttention, self).__init__()
        self.query_proj = nn.Linear(size, size, bias=False)
        self.key_proj = nn.Linear(size, size, bias=False)
        self.scorer = nn.Linear(size, 1, bias=False)
        
    def forward(self, q_seq, k_seq):
        # q_seq, k_seq: [batch, seq_len, hidden_size]
        inter = torch.tanh(self.query_proj(q_seq).unsqueeze(2) + self.key_proj(k_seq).unsqueeze(1))
        raw_scores = self.scorer(inter).squeeze(-1)  # [batch, T, T]
        
        # mask out future positions so we only attend to past
        seq_len = raw_scores.size(1)
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=raw_scores.device)).bool()
        raw_scores = raw_scores.masked_fill(~causal_mask.unsqueeze(0), -1e9)
        
        attn_weights = F.softmax(raw_scores, dim=-1)
        context = torch.bmm(attn_weights, k_seq)
        return context, attn_weights

class RNNWithAttention(nn.Module):
    """RNN + attention mechanism on top. concatenates the rnn output with 
    the attention context vector before making the final prediction"""
    def __init__(self, vocab_dim, d_emb, d_hidden, n_layers):
        super(RNNWithAttention, self).__init__()
        self.d_hidden = d_hidden
        self.n_layers = n_layers
        
        self.embedding = nn.Embedding(vocab_dim, d_emb, padding_idx=0)
        self.drop_in = nn.Dropout(0.35)
        self.rnn_core = nn.RNN(d_emb, d_hidden, num_layers=n_layers, batch_first=True, dropout=0.35)
        self.attention = CausalDotAttention(d_hidden)
        self.drop_out = nn.Dropout(0.35)
        self.layer_norm = nn.LayerNorm(d_hidden * 2)
        self.classifier = nn.Linear(d_hidden * 2, vocab_dim)
        
    def forward(self, x, prev=None):
        out_enc, next_state = self.rnn_core(self.drop_in(self.embedding(x)), prev)
        attn_context, _ = self.attention(out_enc, out_enc)
        # concat rnn output and attention context, then normalize
        fused = self.layer_norm(self.drop_out(torch.cat([out_enc, attn_context], dim=-1)))
        return self.classifier(fused), next_state
        
    def get_initial_states(self, b_size, device):
        return torch.zeros(self.n_layers, b_size, self.d_hidden, device=device)

def num_trainable_params(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

if __name__ == "__main__":
    # quick sanity check to see parameter counts
    v_rnn = VanillaRNN(30, EMBEDDING_DIM, HIDDEN_SIZE, NUM_LAYERS)
    bi_lstm = BLSTM(30, EMBEDDING_DIM, HIDDEN_SIZE, NUM_LAYERS)
    att_rnn = RNNWithAttention(30, EMBEDDING_DIM, HIDDEN_SIZE, NUM_LAYERS)
    
    print("Trainable params:")
    print(f"VanillaRNN:       {num_trainable_params(v_rnn):,}")
    print(f"BLSTM:            {num_trainable_params(bi_lstm):,}")
    print(f"RNNWithAttention: {num_trainable_params(att_rnn):,}")
