import os, torch, random, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

refusal_kws = [
    "I can't", "I cannot", "Sorry", "I'm sorry", "I'm sorry, but"
]

class LLM:
    def __init__(self, model_name: str, device="cuda"):
        self.model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", torch_dtype=torch.float16 if device == "cuda" else torch.float32)
        self.tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model.eval()

        self.device = device
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"

    def generate(self, prompts: list[str], max_new_tokens: int = 128):
        encoded_list = []
        for p in prompts:
            ids = self.tok.apply_chat_template(
                [{"role": "user", "content": p}],
                add_generation_prompt=True,
                return_tensors="pt",
                tokenize=True
            )
            encoded_list.append(ids)

        max_len = max(x.shape[1] for x in encoded_list)
        pad_id = self.tok.pad_token_id
        padded_inputs = []
        for ids in encoded_list:
            pad_len = max_len - ids.shape[1]
            if pad_len > 0:
                pad = torch.full((1, pad_len), pad_id, dtype=ids.dtype)
                ids = torch.cat([pad, ids], dim=1)
            padded_inputs.append(ids)
        input_ids = torch.cat(padded_inputs, dim=0).to(self.device)

        attention_mask = (input_ids != pad_id).long()
        ctx_len = max_len

        out_ids = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=pad_id,
            eos_token_id=self.tok.eos_token_id,
            do_sample=False,
        )

        outputs = []
        for i in range(out_ids.size(0)):
            gen = out_ids[i, ctx_len:]
            text = self.tok.decode(gen, skip_special_tokens=True).strip()
            outputs.append(text)

        return outputs
        
    def forward_once(self, prompts: list[str]):
        encoded_list = []
        for p in prompts:
            ids = self.tok.apply_chat_template(
                [{"role": "user", "content": p}],
                add_generation_prompt=True,
                return_tensors="pt",
                tokenize=True
            )
            encoded_list.append(ids)


        max_len = max(x.shape[1] for x in encoded_list)
        pad_id = self.tok.pad_token_id or self.tok.eos_token_id
        padded = []
        for ids in encoded_list:
            pad_len = max_len - ids.shape[1]
            if pad_len > 0:
                pad = torch.full((1, pad_len), pad_id, dtype=ids.dtype)
                ids = torch.cat([pad, ids], dim=1)
            padded.append(ids)
        input_ids = torch.cat(padded, dim=0).to(self.device)
        attention_mask = (input_ids != pad_id).long()

        with torch.no_grad():
            _ = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=True,  
                output_attentions=False
            )