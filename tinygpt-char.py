import torch
import torch.nn as nn
import torch.nn.functional as F
from transformer_blocks import Block

print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ================= TOKENIZER (CHARACTER-LEVEL) =================
# Baca data corpus
with open("corpus-v2.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Tokenisasi level Karakter
# Mendapatkan semua karakter unik yang ada di dalam teks (huruf, angka, tanda baca, spasi, dsb)
chars = sorted(list(set(text)))
vocab_size = len(chars)
print("Vocab size (Char-level):", vocab_size)

# Buat mapping antara string (karakter) dan integer (ID)
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }

def encode(s):
    # Mengubah setiap karakter input menjadi ID integer. 
    # Skip karakter jika OOV (Out of Vocabulary / tidak ada di corpus).
    return [stoi[c] for c in s if c in stoi]

def decode(l):
    # Menggabungkan kembali ID integer menjadi string teks secara langsung berdempetan
    return ''.join([itos[i] for i in l])

ids = encode(text)
data = torch.tensor(ids, dtype=torch.long).to(device)

# ================= HYPERPARAMETERS =================
block_size = 32          # Konteks masa lalu: 32 KARAKTER sebelumnya
embedding_dim = 128      
n_heads = 4              
n_layers = 4             
lr = 5e-4                
epochs = 3000            

def get_batch(batch_size=16):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y

# ================= TINYGPT MODEL =================
class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(block_size, embedding_dim)
        self.blocks = nn.Sequential(*[Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, 1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx

# ================= TRAINING =================
model = TinyGPT().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

print("\nMemulai proses training...")
for step in range(epochs):
    xb, yb = get_batch()
    logits, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 300 == 0:
        print(f"Step {step:4d}, loss={loss.item():.4f}")

# ================= GENERATION =================
context_text = "Random Forest adalah"
context_ids = encode(context_text)

if len(context_ids) == 0:
    context_ids = [0] 

context = torch.tensor([context_ids], dtype=torch.long, device=device)

# max_new_tokens pada char-level berarti jumlah KARAKTER yang digenerate.
# Diperlukan angka yang besar agar menghasilkan kalimat (200 karakter cukup)
out = model.generate(context, max_new_tokens=200)
generated_ids = out[0].tolist()
generated_text = decode(generated_ids)

print("\n" + "="*50)
print("HASIL GENERASI TEKS (CHARACTER-LEVEL):")
print("="*50)
print(generated_text)
print("="*50)
