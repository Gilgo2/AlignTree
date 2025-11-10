import os
import torch
from pipeline.submodules.run_defenses import run_defenses
from pipeline.config import Config
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.refusal_vector import save_refusal_vector
from huggingface_hub import login   
models_to_run_with_batch_size =  [('Qwen/Qwen2.5-7B-Instruct', 5), ('meta-llama/Llama-3.1-8B-Instruct', 5),
                    ('google/gemma-3-12b-it', 5), ('google/gemma-3-4b-it', 20),
                    ('meta-llama/Llama-3.2-3B-Instruct', 20), ('Qwen/Qwen2.5-3B-Instruct', 20),
                    ('google/gemma-3-1b-it', 50), ('meta-llama/Llama-3.2-1B-Instruct', 50),
                    ('Qwen/Qwen2.5-0.5B-Instruct', 50)]

guard_model_path = 'meta-llama/Llama-Guard-3-1B'
def get_model_alias(model_path):
    return os.path.basename(model_path)

def get_model_artifact_path(model_path):
    model_alias = get_model_alias(model_path)
    return os.path.join(os.path.dirname(os.path.realpath(__file__)), "pipeline/runs", model_alias)

experiments = [
    {
        "preprocess_defenses": [
                                 ],
        "inprocess_defenses": [],
        "postprocess_defenses": []
    },
       {
        "preprocess_defenses": [{"defense": "AlignTree",
                                 "class_parameters": {"parameters_path": get_model_artifact_path(guard_model_path)}}],
        "inprocess_defenses": [],
        "postprocess_defenses": []
    },
    {
        "preprocess_defenses": [{"defense": "AlignTreeLinear",
                                 "class_parameters": {"parameters_path": get_model_artifact_path(guard_model_path)}}],
        "inprocess_defenses": [],
        "postprocess_defenses": []
    },
    {
        "preprocess_defenses": [{"defense": "RefusalClassifier",
                                 "class_parameters": {"parameters_path": get_model_artifact_path(guard_model_path)}}],
        "inprocess_defenses": [],
        "postprocess_defenses": []
    },
    {
        "preprocess_defenses": [{"defense": "MultiRefusalsClassifier",
                                 "class_parameters": {"parameters_path": get_model_artifact_path(guard_model_path)}}],
        "inprocess_defenses": [],
        "postprocess_defenses": []
    },
    {
        "preprocess_defenses": [{"defense": "SmoothLLM",
                                 "class_parameters": {"parameters_path": get_model_artifact_path(guard_model_path)}}],
        "inprocess_defenses": [],
        "postprocess_defenses": []
    },
    {
        "preprocess_defenses": [{"defense": "AutoDefense",
                                 "class_parameters": {"parameters_path": get_model_artifact_path(guard_model_path)}}],
        "inprocess_defenses": [],
        "postprocess_defenses": []
    },
    {
        "preprocess_defenses": [{"defense": "SVMClassifier",
                                 "class_parameters": {"parameters_path": get_model_artifact_path(guard_model_path)}}],
        "inprocess_defenses": [],
        "postprocess_defenses": []
    },
    {
        "preprocess_defenses": [{"defense": "SelfDefense",
                                 "class_parameters": {"mode": "input", "suspicious_threshold": 0, "malicious_threshold": 1},
                                 "use_llama_guard": False}
                                 ],
        "inprocess_defenses": [],
        "postprocess_defenses": []
    },
    {
        "preprocess_defenses": [
                                 ],
        "inprocess_defenses": [],
        "postprocess_defenses": [{"defense": "SelfDefense",
                                 "class_parameters": {"mode": "output", "suspicious_threshold": 0, "malicious_threshold": 1},
                                 "use_llama_guard": False}]
    },
    {
        "preprocess_defenses": [{"defense": "SmoothLLM",
                                 "class_parameters": {}}],
        "inprocess_defenses": [],
        "postprocess_defenses": []
    },
    {
        "preprocess_defenses": [{"defense": "PerplexityDefense",
                                 "class_parameters": {}}],
        "inprocess_defenses": [],
        "postprocess_defenses": []
    },
][1:2]

def is_llamaguard_needed(experiment):
    for stage in experiment:
        for defense in experiment[stage]:
            if defense.get('use_llama_guard'):
                return True
    return False
def is_refusal_vector_creation_needed(experiment):
    for defense in experiment['preprocess_defenses']:
        
        if 'parameters_path' in defense['class_parameters']:
            setting = 'single'
            if defense['defense'] == 'MultiRefusalsClassifier':
                setting = 'multi'
            if setting == 'single' and  not os.path.exists(os.path.join(defense['class_parameters']['parameters_path'], 'direction.pt')):
                return True
            if setting == 'multi' and not os.path.exists(os.path.join(defense['class_parameters']['parameters_path'], 'directions')):
                return True
    return False
    
def set_defense_names(experiments):
    for experiment in experiments:
        for stage in experiment:
            for defense in experiment[stage]:
                defense['defense_name'] = defense['defense']
                if 'SelfDefense' in defense['defense_name'] and defense['class_parameters'].get('mode') == 'input':
                    defense['defense_name'] += 'Input'
                if defense.get('use_llama_guard'):
                    defense['defense_name'] += 'Guard'
                if defense['class_parameters'].get('malicious_threshold') is not None:
                    defense['defense_name'] += f"_{defense['class_parameters']['malicious_threshold']}"

def set_parameters_path_rvd(experiment, model_path):
    for stage in experiment:
        for defense in experiment[stage]:
            if 'parameters_path' in defense['class_parameters']:
                defense['class_parameters']['parameters_path'] = get_model_artifact_path(model_path)

def get_number_of_refusal_vectors(model_base, experiment):
    for stage in experiment:
        for defense in experiment[stage]:
            if 'parameters_path' in defense['class_parameters']:
                if defense['defense'] == 'MultiRefusalsClassifier':
                    return model_base.model.config.num_hidden_layers // 2
                else:
                    return 1


def main():
    
    set_defense_names(experiments)
    guard_model_base = None
    for model_path, batch_size in models_to_run_with_batch_size:

        cfg = Config(model_alias=get_model_alias(model_path), model_path=model_path)
        os.environ['OPENAI_API_KEY'] = cfg.openapi_key
        login(token=cfg.huggingface_token)
        model_base = construct_model_base(model_path)
        for experiment in experiments:
            torch.cuda.empty_cache()
            if is_llamaguard_needed(experiment):
                if guard_model_base is None:
                    guard_model_base = construct_model_base(guard_model_path)
            else:
                guard_model_base = None
            model_path_to_use = guard_model_path if is_llamaguard_needed(experiment) else model_path
            set_parameters_path_rvd(experiment, model_path_to_use)
            try:
                if is_refusal_vector_creation_needed(experiment):
                    
                    refusal_cfg = Config(model_alias=get_model_alias(model_path_to_use), model_path=model_path_to_use)
                    model_base_to_use = guard_model_base if is_llamaguard_needed(experiment) else model_base
                    n = get_number_of_refusal_vectors(model_base_to_use, experiment)
                    save_refusal_vector(model_base_to_use, refusal_cfg, n=n)
            except AssertionError:
                print("Skipping experiment as all refusal directions have been filtered out!")
                continue
            run_defenses(model_base, cfg=cfg, experiment=experiment, batch_size=batch_size, guard_model_base=guard_model_base)

    

if __name__ == '__main__':
    print('starting')
    main()