"""A tiny randomly-initialised Qwen2 plus a byte tokenizer: the REAL transformers generate()
path, with no model download. Used by the integration tests and by CI."""
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

class Enc(dict):
    def to(self, device):
        return Enc({k: v.to(device) for k, v in self.items()})

class ByteTok:
    eos_token_id = 1; pad_token_id = 0; eos_token = "<eos>"; pad_token = "<pad>"
    def __call__(self, text, return_tensors=None, add_special_tokens=True, **kw):
        ids = [min(b + 2, 257) for b in text.encode("utf-8")]
        if return_tensors == "pt":
            t = torch.tensor([ids]); return Enc(input_ids=t, attention_mask=torch.ones_like(t))
        return {"input_ids": ids}
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "".join(f"<{m['role']}>{m['content']}\n" for m in msgs) + "<assistant>"
    def decode(self, ids, skip_special_tokens=False, **kw):
        if hasattr(ids, "tolist"): ids = ids.tolist()
        return bytes(max(0, min(255, i - 2)) for i in ids if i >= 2).decode("utf-8", errors="replace")

def tiny(layers=4):
    cfg = Qwen2Config(vocab_size=258, hidden_size=128, intermediate_size=256, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                      eos_token_id=1, pad_token_id=0, tie_word_embeddings=True)
    torch.manual_seed(0)
    return Qwen2ForCausalLM(cfg).eval(), ByteTok()
