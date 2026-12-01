"""train1 v3: a dry run of train.py's loop on the laptop CPU with a STAND-IN model (a few tiny linear layers under the
real module names; the real processor and tokenizer; real export rows and pictures). It checks the code paths only
(picture threads, checks on the val sub-sample, per-epoch adapters, the STOP file, resume, the bench), never quality.
  TRAIN1_DEVICE=cpu CUDA_VISIBLE_DEVICES= python -I dry_run_train.py --data DIR --model MODEL_DIR --out DIR [train.py args]"""
import os, sys, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, transformers


class Layer(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.self_attn = torch.nn.Module()
        for k in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            setattr(self.self_attn, k, torch.nn.Linear(d, d, bias=False))
        self.gradient_checkpointing = False

    def forward(self, x):
        a = self.self_attn
        return x + a.o_proj(torch.tanh(a.q_proj(x) + a.k_proj(x) + a.v_proj(x)))


class Fake(torch.nn.Module):
    def __init__(self, vocab, d=32):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.embed = torch.nn.Embedding(vocab, d)
        self.model.language_model.layers = torch.nn.ModuleList([Layer(d), Layer(d)])
        self.head = torch.nn.Linear(d, vocab, bias=False)
        self.config = types.SimpleNamespace(model_type='fake', to_dict=lambda: {}, get=lambda *a: None)
        self.seen_pictures = 0

    def gradient_checkpointing_enable(self, **kw):
        for m in self.modules():
            if hasattr(m, 'gradient_checkpointing'):
                m.gradient_checkpointing = True

    def enable_input_require_grads(self):
        pass

    def get_input_embeddings(self):
        return self.model.language_model.embed

    def prepare_inputs_for_generation(self, *a, **k):
        raise NotImplementedError

    def forward(self, input_ids=None, pixel_values=None, image_grid_thw=None, use_cache=False, logits_to_keep=None, **kw):
        if pixel_values is not None:
            assert pixel_values.shape[0] > 0 and image_grid_thw.shape[0] > 0
            self.seen_pictures += int(image_grid_thw.shape[0])
        x = self.model.language_model.embed(input_ids)
        for l in self.model.language_model.layers:
            x = l(x)
        x = x[:, logits_to_keep] if logits_to_keep is not None else x
        return types.SimpleNamespace(logits=self.head(x))


def fake_from_pretrained(path, **kw):
    import json
    vocab = max(json.load(open(os.path.join(path, 'tokenizer.json')))['model']['vocab'].values()) + 2000
    return Fake(vocab).to(torch.bfloat16 if False else torch.float32)


transformers.AutoModelForImageTextToText.from_pretrained = staticmethod(fake_from_pretrained)
import train
train.main()
