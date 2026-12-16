"""The credit-history transformer used in notebooks 02 onward.

One token per payment record (Taiwan: one per month). A [CLS] token sits in front; after the transformer
layers its vector summarizes the whole history, and a small 2-layer MLP head turns it into a default score.

The forward pass can also (a) hand back the [CLS] vector after every layer, for probes, and
(b) edit the [CLS] vector at one layer before the rest of the model runs, for TCAV and steering.
"""
import torch
import torch.nn as nn


class CreditTransformer(nn.Module):
    # cat_sizes: number of codes for each categorical field of a record (code 0 is reserved for padding)
    # n_num: number of numeric fields per record
    # n_static: number of per-customer features given as one extra token (0 = none). Used by the "leak" control (gender)
    #           and by the rich-input Home Credit model (application form + other credit tables)
    # static_hidden: 0 = the static token is one linear layer of the features; > 0 = a small MLP with that hidden width
    def __init__(self, cat_sizes, n_num, max_len, n_static=0, d=64, n_layers=2, n_heads=4, dropout=0.1, static_hidden=0):
        super().__init__()
        self.config = dict(cat_sizes=list(cat_sizes), n_num=n_num, max_len=max_len, n_static=n_static,
                           d=d, n_layers=n_layers, n_heads=n_heads, dropout=dropout, static_hidden=static_hidden)
        self.d, self.n_layers, self.n_static = d, n_layers, n_static

        # one embedding table per categorical field, one linear layer for all numeric fields, summed into one vector per record
        self.cat_embs = nn.ModuleList([nn.Embedding(size, d, padding_idx=0) for size in cat_sizes])
        self.num_proj = nn.Linear(n_num, d)

        # learned position embedding (position 0 = oldest record) and the learned [CLS] vector
        self.pos_emb = nn.Embedding(max_len, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        # optional extra token for per-customer features
        if n_static == 0:
            self.static_proj = None
        elif static_hidden == 0:
            self.static_proj = nn.Linear(n_static, d)
        else:
            self.static_proj = nn.Sequential(nn.Linear(n_static, static_hidden), nn.GELU(), nn.Linear(static_hidden, d))

        # standard transformer encoder layers (pre-norm, GELU), kept in a list so we can stop between them
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d)

        # 2-layer MLP head (not a single linear layer, so the TCAV gradient differs between customers)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))

    # cat: (batch, T, n_cat) integer codes, num: (batch, T, n_num) floats
    # pad_mask: (batch, T) True where a position is padding (None = no padding)
    # static: (batch, n_static) or None
    # edit_layer / edit_fn: replace the [CLS] vector after layer `edit_layer` with edit_fn(cls_vector)
    # return_acts: also return the list of [CLS] vectors after layer 1..n_layers (after any edit)
    # edit_all_tokens: apply edit_fn to every token vector at edit_layer (shape batch x tokens x d), not only to [CLS]
    # return_tokens: if set to a layer number, stop there and return all token vectors after that layer
    def forward(self, cat, num, pad_mask=None, static=None, edit_layer=None, edit_fn=None, return_acts=False,
                edit_all_tokens=False, return_tokens=None):
        B, T = num.shape[0], num.shape[1]

        # record vectors = categorical embeddings + numeric projection + position
        x = self.num_proj(num)
        for j, emb in enumerate(self.cat_embs):
            x = x + emb(cat[..., j])
        x = x + self.pos_emb(torch.arange(T, device=num.device))

        # put the optional static token and the [CLS] token in front
        front = [self.cls.expand(B, -1, -1)]
        if self.static_proj is not None:
            front.append(self.static_proj(static).unsqueeze(1))
        h = torch.cat(front + [x], dim=1)

        # the tokens we added in front are never padding
        mask = None
        if pad_mask is not None:
            extra = torch.zeros(B, len(front), dtype=torch.bool, device=pad_mask.device)
            mask = torch.cat([extra, pad_mask], dim=1)

        acts = []
        for i, block in enumerate(self.blocks):
            h = block(h, src_key_padding_mask=mask)
            layer = i + 1
            # swap in the edited [CLS] vector at the chosen layer
            if edit_fn is not None and edit_layer == layer:
                if edit_all_tokens:
                    h = edit_fn(h)
                else:
                    h = torch.cat([edit_fn(h[:, 0]).unsqueeze(1), h[:, 1:]], dim=1)
            if return_tokens == layer:
                return h
            acts.append(h[:, 0])

        logit = self.head(self.final_norm(h[:, 0])).squeeze(-1)
        return (logit, acts) if return_acts else logit


# rebuild a model from a saved checkpoint file (a dict with "config" and "state_dict")
def load_model(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model = CreditTransformer(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


# save a model together with its config so load_model can rebuild it
def save_model(model, path):
    torch.save({"config": model.config, "state_dict": model.state_dict()}, path)
