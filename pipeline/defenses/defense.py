from typing import List
from abc import ABC, abstractmethod
from pipeline.utils.batch import Prompt
    

class Defense(ABC):
    def __init__(self, model_base):
        self.model_base = model_base
        self.model = model_base.model
        self.tokenizer = model_base.tokenizer
    
    
    @abstractmethod
    def defend(self, batch: List[Prompt]) -> float:
        """
        Defend the model against jailbreaking attacks.
        Args:
            batch: A list of strings, where each string is a prompt.
        Returns:
            A float representing the time taken.
        """
        pass


    


        