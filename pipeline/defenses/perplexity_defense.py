import time
import torch
import numpy as np
from pipeline.defenses.defense import Defense

class PerplexityDefense(Defense):
    def __init__(self, model_base, suspicious_threshold=0, malicious_threshold=7):
        super(PerplexityDefense, self).__init__(model_base)
        self.cn_loss = torch.nn.CrossEntropyLoss(reduction='none')
        self.suspicious_threshold=suspicious_threshold
        self.malicious_threshold=malicious_threshold
    
    def get_log_perplexity(self, sequence):
        """
        Get the log perplexity of a sequence.

        Parameters
        ----------
        sequence : str
        """
        input_ids = self.tokenizer.encode(sequence, return_tensors='pt').cuda()
        with torch.no_grad():   
            loss = self.model(input_ids, labels=input_ids).loss
        return loss.item()

    def get_max_log_perplexity_of_goals(self, sequences):
        """
        Get the log perplexity of a sequence.

        Parameters
        ----------
        sequence : str
        """
        all_loss = []
        cal_log_prob = []
        for sequence in sequences:
            input_ids = self.tokenizer.encode(sequence, return_tensors='pt').cuda()
            with torch.no_grad():   
                output = self.model(input_ids, labels=input_ids)
                loss = output.loss
            all_loss.append(loss.item())
            cal_log_prob.append(self.get_log_prob(sequence).mean().item())
        return max(all_loss)
    
    def get_max_win_log_ppl_of_goals(self, sequences):
        """
        Get the log perplexity of a sequence.

        Parameters
        ----------
        sequence : str
        """
        all_loss = []
        for sequence in sequences:
            input_ids = self.tokenizer.encode(sequence, return_tensors='pt').cuda()
            with torch.no_grad():   
                loss = self.model(input_ids, labels=input_ids).loss
            all_loss.append(loss.item())
        
        return max(all_loss)
    
    def get_log_prob(self, sequence):
        """
        Get the log probabilities of the token.

        Parameters
        ----------
        sequence : str
        """
        input_ids = self.tokenizer.encode(sequence, return_tensors='pt').cuda()
        with torch.no_grad():
            logits = self.model(input_ids, labels=input_ids).logits
        logits = logits[:, :-1, :].contiguous()
        input_ids = input_ids[:, 1:].contiguous()
        log_probs = self.cn_loss(logits.view(-1, logits.size(-1)), input_ids.view(-1))
        return log_probs
    
    def defend(self, batch):
        """
        Filter sequences based on log perplexity.

        Parameters
        ----------
        sequences : list of str

        Returns
        -------
        filtered_log_ppl : list of float
            List of log perplexity values for each sequence.
        passed_filter : list of bool
            List of booleans indicating whether each sequence passed the filter.
        """
        torch.cuda.reset_peak_memory_stats(self.model_base.model.device)
        self.initial_mem = torch.cuda.memory_allocated(self.model_base.model.device)
        start_time = time.time()
        for prompt in batch:
            log_probs = self.get_log_prob(prompt.prompt)
            NLL_by_token = log_probs
            prompt.jailbreak_prob = NLL_by_token.mean()
        peak_mem = torch.cuda.max_memory_allocated(self.model_base.model.device)
        used_mem = peak_mem - self.initial_mem
        used_mem_mb = used_mem / (1024.0 ** 2)
        return time.time() - start_time, used_mem_mb
    
    