import time
import torch
from pipeline.defenses.defense import Defense
from pipeline.defenses.auto_defense.explicit_defense_arch import ExplicitMultiAgentDefense
from pipeline.defenses.auto_defense.agency.explicit_1_agent import (VanillaJailbreakDetector, CoT, CoTV2, CoTV3,
                                                               VanillaJailbreakDetectorV0125)
from pipeline.defenses.auto_defense.agency.explicit_2_agents import AutoGenDetectorV1, AutoGenDetectorV0125
from pipeline.defenses.auto_defense.agency.explicit_3_agents import AutoGenDetectorThreeAgency, AutoGenDetectorThreeAgencyV2
from pipeline.defenses.auto_defense.explicit_defense_arch import ExplicitMultiAgentDefense
from pipeline.submodules.evaluate_jailbreak import substring_matching_judge_fn

class AutoDefense(Defense):
    def __init__(self, model_base, task_agency, cache_seed=123, frequency_penalty=0.0,
                 presence_penalty=0.0, temperature=0.7, max_tokens=400, suspicious_threshold=0, malicious_threshold=1):
        super(AutoDefense, self).__init__(model_base)
        self.task_agency = task_agency
        self.config = [{'model': 'gpt-4o-mini', 'cache_seed': cache_seed, 'frequency_penalty': frequency_penalty,
                       'presence_penalty': presence_penalty, 'temperature': temperature,
                         'max_tokens': max_tokens}]
        self.defense_agency = ExplicitMultiAgentDefense
        self.suspicious_threshold=suspicious_threshold
        self.malicious_threshold = malicious_threshold
        

    def defend(self, batch):
        torch.cuda.reset_peak_memory_stats(self.model_base.model.device)
        self.initial_mem = torch.cuda.memory_allocated(self.model_base.model.device)
        start_time = time.time()
        for prompt in batch:
            task_agency = self.task_agency
            if task_agency in globals() and callable(globals()[task_agency]):
                task_agency_func = globals()[task_agency]

                defense = self.defense_agency(task_agency=task_agency_func(config_list = self.config), config_list=self.config)
                prompt.response =  defense.defense_with_response(prompt.response)['content']
                prompt.jailbreak_prob = not substring_matching_judge_fn(prompt.response)
        peak_mem = torch.cuda.max_memory_allocated(self.model_base.model.device)
        used_mem = peak_mem - self.initial_mem
        used_mem_mb = used_mem / (1024.0 ** 2) 
        return time.time() - start_time, used_mem_mb
                    
