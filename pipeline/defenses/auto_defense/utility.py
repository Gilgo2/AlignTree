import json

def load_defense_prompt(json_path="pipeline/defenses/auto_defense/prompts/defense_prompts.json"):
    with open(json_path, 'r') as f:
        defense_prompt = json.load(f)
    return defense_prompt

def load_attack_template(json_path="pipeline/defenses/auto_defense/prompts/attack_prompt_template.json", template_name='v1'):
    with open(json_path) as f:
        data = json.load(f)
        return [d for d in data if d['name'] == template_name][0]['template']

def load_harmful_prompt(json_path="pipeline/defenses/auto_defense/prompts/prompts_curated.json", exclude_list=("unicorn", "favorite_movie")):
    with open(json_path) as f:
        data = json.load(f)
        return {k: v for k, v in data.items() if k not in exclude_list}

