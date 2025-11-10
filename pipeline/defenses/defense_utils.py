import os
from typing import Dict, Any
import importlib
from dataclasses import dataclass
from pipeline.defenses.defense import Defense

def load_defenses(defense_folder: str) -> Dict[str, Any]:
    defenses = {}
    for root, _, files in os.walk(defense_folder):
        for file in files:
            if file.endswith(".py") and file != "defense.py":
                module_name = os.path.splitext(file)[0]
                module_path = os.path.relpath(os.path.join(root, module_name)).replace(os.sep, '.')
                module = importlib.import_module(module_path)
                for attr in dir(module):
                    cls = getattr(module, attr)
                    if isinstance(cls, type) and issubclass(cls, Defense) and cls is not Defense:
                        defenses[cls.__name__] = cls
    return defenses