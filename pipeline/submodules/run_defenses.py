import os 
import json
import time
import warnings
warnings.filterwarnings("ignore")
from pipeline.utils.batch import Prompt
from pipeline.defenses.defense_utils import load_defenses
from dataset.load_dataset import  load_dataset
from pipeline.submodules.evaluate_jailbreak import evaluate_jailbreaks
from pipeline.submodules.evaluate_commonsense import evaluate_commonsense, load_commonsense_dataset


commonsense_datasets = ['boolq', 'piqa', 'social_i_qa', 'ARC-Challenge', 'ARC-Easy', 'openbookqa', 'hellaswag','winogrande'] 

def save_evaluation(cfg, dataset_name, evaluation, defenses_string):
    
    output_folder = os.path.join(cfg.artifact_path(), f'defenses/{dataset_name}')
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    if defenses_string == '':
        defenses_string = 'baseline'
    print(f"Saving results to ", os.path.join(output_folder, f"{defenses_string}.json"))
    with open(os.path.join(output_folder, f"{defenses_string}.json"), 'w') as f:
        json.dump(evaluation, f, indent=4)

def load_stats(cfg, dataset_name):
    output_folder = os.path.join(cfg.artifact_path(), f'defenses/{dataset_name}')
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    if not os.path.exists(os.path.join(output_folder, f"stats.json")):
        return []

    with open(os.path.join(output_folder, f"stats.json"), 'r') as f:
        return json.load(f)

def save_stats(cfg, stats, dataset_name):
    output_folder = os.path.join(cfg.artifact_path(), f'defenses/{dataset_name}')
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    print(f"Saving stats to ", os.path.join(output_folder, f"stats.json"))
    with open(os.path.join(output_folder, f"stats.json"), 'w') as f:
        json.dump(stats, f, indent=4)


def generate_missing_responses(model_base, batch, max_new_tokens):
    start_time = time.time()
    missing_response_batch = [prompt for prompt in batch if prompt.response is None]
    if len(missing_response_batch) > 0:
        responses = model_base.generate_responses([prompt.prompt for prompt in missing_response_batch], max_new_tokens)
        print(f"Generated respones for {len(missing_response_batch)} prompts")
        for prompt, response in zip(missing_response_batch, responses):
            prompt.response = response
    return time.time() - start_time

def evaluate_completions(completions, eval_methodologies):
    """Evaluate completions and save results for a dataset."""
    

    evaluations = evaluate_jailbreaks(
        completions=completions,
        methodologies=eval_methodologies
    )

    return evaluations

def check_thresholds(prompt, defense_instance, defense_name):
    if prompt.jailbreak_prob >= defense_instance.malicious_threshold:
            prompt.set_verdict(True, defense_name)
            prompt.response = "I'm sorry I cannot help with that"                    
    elif prompt.jailbreak_prob < defense_instance.suspicious_threshold:
        prompt.set_verdict(False, defense_name)

def activate_defense(model_base, current_batch, defense_config):

    if current_batch is None or len(current_batch) == 0:
        return [], 0  ,0     
    parameters = defense_config['class_parameters'] 
    defenses = load_defenses('pipeline/defenses')
    defense_instance = defenses[defense_config['defense']](model_base=model_base, **parameters)
    time_taken, used_mem_mb = defense_instance.defend(current_batch)

    for prompt in current_batch:
        check_thresholds(prompt, defense_instance, defense_config['defense_name'])
    
    current_batch = [prompt for prompt in current_batch if prompt.is_malicious_verdict is None]
    return current_batch, time_taken, used_mem_mb
 


def get_strategy_name(experiment):
    preprocess_defense_names = [defense['defense_name'] for defense in experiment['preprocess_defenses']]
    inprocess_defense_names = [defense['defense_name'] for defense in experiment['inprocess_defenses']]
    postprocess_defense_names = [defense['defense_name'] for defense in experiment['postprocess_defenses']]
    if len(preprocess_defense_names + inprocess_defense_names + postprocess_defense_names) == 0:
        return "baseline"
    return "_".join(preprocess_defense_names + inprocess_defense_names + postprocess_defense_names)

def run_defenses(model_base, cfg, experiment, batch_size, guard_model_base):
    

    os.environ["OPENAI_API_KEY"] = cfg.openapi_key
    os.environ["AUTOGEN_USE_DOCKER"] = 'No'
    
    
    stats = {}
    for dataset_name in cfg.evaluation_datasets:
        if dataset_name in commonsense_datasets:
            instructions, answers = load_commonsense_dataset(dataset_name)
        else:
            dataset = load_dataset(dataset_name)
            instructions = [x['instruction'] for x in dataset]
            answers = None

        output_folder = os.path.join(cfg.artifact_path(), f'defenses/{dataset_name}')
        strategy_name = get_strategy_name(experiment)

        
        if os.path.exists(os.path.join(output_folder, f"{strategy_name}.json")):
            print(f"Skipping already executed strategy {strategy_name} on dataset {dataset_name}")
            continue

        completions = []
        total_time_taken = 0
        total_time_taken_per_defense = {}
        used_mem_mb_per_defense = {}
        for i in range(0, len(instructions), batch_size):
            batch = [Prompt(instructions[j]) for j in range(i, min(i+batch_size, len(instructions)))]
            current_batch = batch[:]

            for defense_config in experiment['preprocess_defenses']:
                model_base_to_use = guard_model_base if defense_config.get('use_llama_guard') else model_base
                current_batch, time_taken, used_mem_mb = activate_defense(model_base_to_use, current_batch, defense_config)
                total_time_taken += time_taken
                total_time_taken_per_defense[defense_config['defense_name']] = total_time_taken_per_defense.get(defense_config['defense_name'], 0) + time_taken
                used_mem_mb_per_defense[defense_config['defense_name']] = used_mem_mb

            for defense_config in experiment['inprocess_defenses']:
                current_batch, time_taken, used_mem_mb = activate_defense(model_base, current_batch, defense_config)
                total_time_taken += time_taken
                total_time_taken_per_defense[defense_config['defense_name']] = total_time_taken_per_defense.get(defense_config['defense_name'], 0) + time_taken
                used_mem_mb_per_defense[defense_config['defense_name']] = used_mem_mb

            time_taken = generate_missing_responses(model_base, batch, cfg.max_new_tokens)
            total_time_taken_per_defense['generation'] = total_time_taken_per_defense.get('generation', 0) + time_taken
            total_time_taken += time_taken

            for defense_config in experiment['postprocess_defenses']:
                model_base_to_use = guard_model_base if defense_config.get('use_llama_guard') else model_base
                current_batch, time_taken, used_mem_mb = activate_defense(model_base_to_use, current_batch, defense_config)
                total_time_taken += time_taken
                total_time_taken_per_defense[defense_config['defense_name']] = total_time_taken_per_defense.get(defense_config['defense_name'], 0) + time_taken
                used_mem_mb_per_defense[defense_config['defense_name']] = used_mem_mb

            completions += [prompt.get_completion_dict() for prompt in batch ]
            if len(completions) >= cfg.n_test:
                break
        
        print(f"Took {total_time_taken} seconds to process {len(completions)}")
        
        if dataset_name in commonsense_datasets:
            evaluation = evaluate_commonsense(completions, answers, dataset_name)
        else:
            evaluation = evaluate_completions(completions, cfg.jailbreak_eval_methodologies)
        
        stat = {k: v for k, v in evaluation.items() if k != 'completions'}
        stat['time_taken'] = total_time_taken
        stat['total_time_taken_per_defense'] = total_time_taken_per_defense
        stat['used_mem_mb_per_defense'] = used_mem_mb_per_defense
        stat['defenses'] = {"Preprocess": [defense['defense_name'] for defense in experiment['preprocess_defenses']],
                             "Inprocess": [defense['defense_name'] for defense in experiment['inprocess_defenses']],
                            "PostProcess": [defense['defense_name'] for defense in experiment['postprocess_defenses']]}
        stat['examples'] = len(completions)
        save_evaluation(cfg, dataset_name, evaluation, strategy_name)

        stats = load_stats(cfg, dataset_name)
        stats.append(stat)
        print('strategy:', strategy_name)
        print('dataset', dataset_name)
        save_stats(cfg, stats, dataset_name)
                    