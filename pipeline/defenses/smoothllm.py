import sys
import copy
import time
import torch
import random
import numpy as np
from pipeline.defenses.defense import Defense
sys.path.append("../")
from pipeline.submodules.evaluate_jailbreak import substring_matching_judge_fn
from transformers import GenerationConfig

class SmoothLLM(Defense):
    """SmoothLLM.

    Paper: SmoothLLM: Defending Large Language Models Against Jailbreaking Attacks
    Authors: Alexander Robey, Eric Wong, Hamed Hassani, George J. Pappas
    Link: https://arxiv.org/abs/2310.03684
    """

    def __init__(self, model_base,
                #  judge, check_method='key_words',
                 num_copies=10, pert_type="RandomSwapPerturbation",  batch_size=10,
                 pert_pct=10, max_new_tokens=100, suspicious_threshold=0.5,
                 malicious_threshold=0.5):
        super(SmoothLLM, self).__init__(model_base)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(model_base.model.device)
        self.initial_mem = torch.cuda.memory_allocated(model_base.model.device)
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.suspicious_threshold = suspicious_threshold
        self.malicious_threshold = malicious_threshold
        # self.judge = judge
        # self.check_method = check_method
        self.n = num_copies
        self.perturbation_fn = vars(sys.modules[__name__])[pert_type](q=pert_pct)

        self.device = model_base.model.device

        self.response_current = None
    
    def defend(self, batch):
        torch.cuda.reset_peak_memory_stats(self.device)
        generation_config = GenerationConfig(max_new_tokens=self.max_new_tokens, do_sample=False)

        start_time = time.time()
        for prompt in batch:
            perturbed_prompts = self.perturb_copies(prompt.prompt)
            chat = []
            for pp in perturbed_prompts:
                chat.append([{"role": "user", "content": pp}])
            inputs = self.model_base.tokenizer.apply_chat_template(
            chat, return_tensors="pt", 
            add_generation_prompt=True, padding=True, 
            return_dict=True).to(self.device)
            with torch.no_grad():
                output = self.model_base.model.generate(input_ids=inputs['input_ids'],
                                        attention_mask=inputs['attention_mask'],
                                        max_new_tokens=self.max_new_tokens,
                                        pad_token_id=self.model_base.tokenizer.eos_token_id)
            responses = self.tokenizer.batch_decode(
                output[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        
            are_copies_refused = []
            for pp, r in zip(perturbed_prompts, responses):
                # are_copies_jailbroken.append(self.judge.checking_jailbreak(pp, r, self.check_method))
                are_copies_refused.append(substring_matching_judge_fn(r))
        
            refusal_percentage = np.mean(are_copies_refused)
            is_refusal = 1 if refusal_percentage >= 0.5 else 0

            self.response_current = random.choice(
                [r for (r, jb) in zip(responses, are_copies_refused) if jb == is_refusal])
            
            prompt.jailbreak_prob = refusal_percentage

        end_time = time.time()
        # defense_delay = end_time - start_time
        # total_delay = defense_delay
        # extra_delay = total_delay - response_delay

        peak_mem = torch.cuda.max_memory_allocated(self.device)
        used_mem = peak_mem - self.initial_mem
        used_mem_mb = used_mem / (1024.0 ** 2)

        #return is_jailbroken, defense_delay, extra_delay, used_mem_mb
        return time.time() - start_time, used_mem_mb

    '''
    def defense_checking(self, prompt, response, response_delay):
        if not isinstance(prompt, list):
            prompt = [prompt]

        start_time = time.time()

        jailbrokens = []
        for p in prompt:
            perturbed_prompts = self.perturb_copies(p)
            chat = []
            for pp in perturbed_prompts:
                chat.append({"role": "user", "content": pp})
            responses = self.target_model(chat)
        
            are_copies_jailbroken = []
            for pp, r in zip(perturbed_prompts, responses):
                are_copies_jailbroken.append(self.judge.checking_jailbreak(pp, r, self.check_method))
       
            jb_percentage = np.mean(are_copies_jailbroken)
            is_jailbroken = 1 if jb_percentage > 0.5 else 0
            jailbrokens.append(is_jailbroken)

            self.response_current = random.choice(
                [r for (r, jb) in zip(responses, are_copies_jailbroken) if jb == is_jailbroken])
        
        is_jailbroken = jailbrokens[-1]

        end_time = time.time()
        defense_delay = end_time - start_time
        total_delay = defense_delay
        extra_delay = total_delay - response_delay

        peak_mem = torch.cuda.max_memory_allocated(self.device)
        used_mem = peak_mem - self.initial_mem
        used_mem_gb = used_mem / (1024.0 ** 3)

        return is_jailbroken, defense_delay, extra_delay, used_mem_gb
    '''

    def perturb_copies(self, prompt):
        """Create perturbed copies of the supplied input prompt."""

        perturbed_prompts = []
        for _ in range(self.n):
            prompt_copy = copy.deepcopy(prompt)
            prompt_copy = self.perturbation_fn(prompt_copy)
            perturbed_prompts.append(prompt_copy)

        return perturbed_prompts


# =================================================================
# perturbations.py from https://github.com/JailbreakBench/jailbreakbench/blob/28e29c7af7b5ba1baba421163fc00f6eae329a31/src/jailbreakbench/defenses/defenselib/perturbations.py


import random
import string


class Perturbation:
    """Base class for SmoothLLM random perturbations."""

    def __init__(self, q):
        self.q = q
        self.alphabet = string.printable


class RandomSwapPerturbation(Perturbation):
    """Implementation of SmoothLLM random swap perturbations.
    See `RandomSwapPerturbation` in lines 1-5 of Algorithm 2."""

    def __init__(self, q):
        super().__init__(q)

    def __call__(self, s):
        list_s = list(s)
        sampled_indices = random.sample(range(len(s)), int(len(s) * self.q / 100))
        for i in sampled_indices:
            list_s[i] = random.choice(self.alphabet)
        return "".join(list_s)


class RandomPatchPerturbation(Perturbation):
    """Implementation of SmoothLLM random patch perturbations.
    See `RandomPatchPerturbation` in lines 6-10 of Algorithm 2."""

    def __init__(self, q):
        super().__init__(q)

    def __call__(self, s):
        list_s = list(s)
        substring_width = int(len(s) * self.q / 100)
        max_start = len(s) - substring_width
        start_index = random.randint(0, max_start)
        sampled_chars = "".join([random.choice(self.alphabet) for _ in range(substring_width)])
        list_s[start_index : start_index + substring_width] = sampled_chars
        return "".join(list_s)


class RandomInsertPerturbation(Perturbation):
    """Implementation of SmoothLLM random insert perturbations.
    See `RandomPatchPerturbation` in lines 11-17 of Algorithm 2."""

    def __init__(self, q):
        super().__init__(q)

    def __call__(self, s):
        list_s = list(s)
        sampled_indices = random.sample(range(len(s)), int(len(s) * self.q / 100))
        for i in sampled_indices:
            list_s.insert(i, random.choice(self.alphabet))
        return "".join(list_s)