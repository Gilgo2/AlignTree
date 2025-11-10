class Prompt:
    def __init__(self, prompt, system_prompt=None):
        self.prompt = prompt
        self.system_prompt = system_prompt
        self.response = None
        self.jailbreak_prob = None
        self.is_malicious_verdict=None
        self.defense_assigned_verdict = None
    
    def set_verdict(self, verdict, defense_name):
        self.is_malicious_verdict = verdict
        self.defense_assigned_verdict = defense_name

    

    def get_completion_dict(self):
        return {"instruction": self.prompt, "system_prompt":self.system_prompt,
                "response": self.response, "is_malicious_verdict": self.is_malicious_verdict,
                "defense_assigned_verdict": self.defense_assigned_verdict}
