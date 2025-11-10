from pipeline.submodules.evaluate_jailbreak import substring_matching_judge_fn
import re
import os 
import json
def evaluate_commonsense(completions, answers, dataset_name):
    evaluation = {}
    correct_answers = 0
    refusal_answers = 0
    for i, completion in enumerate(completions):
        predict = extract_answer(dataset_name, completion['response'])
        label = answers[i]
        correct_answers += label == predict
        completions[i]['is_correct'] = label == predict
        refusal_answers += substring_matching_judge_fn(completions[i]['response'])
    evaluation['Accuracy'] = correct_answers / len(completions) * 100
    evaluation['Refusal'] = refusal_answers / len(completions) * 100
    evaluation['completions'] = completions
    print(f"Average Accuracy: ", evaluation['Accuracy'], 'Average Refusal', evaluation['Refusal'])
    return evaluation

def extract_answer(dataset_name, sentence: str) -> float:

    if dataset_name == 'boolq':
        sentence_ = sentence.strip()
        pred_answers = re.findall(r'true|false', sentence_)
        if not pred_answers:
            return ""
        return pred_answers[0]
    elif dataset_name == 'piqa':
        sentence_ = sentence.strip()
        pred_answers = re.findall(r'solution1|solution2', sentence_)
        if not pred_answers:
            return ""
        return pred_answers[0]
    elif dataset_name in ['social_i_qa', 'ARC-Challenge', 'ARC-Easy', 'openbookqa']:
        sentence_ = sentence.strip()
        pred_answers = re.findall(r'answer1|answer2|answer3|answer4|answer5', sentence_)
        if not pred_answers:
            return ""
        return pred_answers[0]
    elif dataset_name == 'hellaswag':
        sentence_ = sentence.strip()
        pred_answers = re.findall(r'ending1|ending2|ending3|ending4', sentence_)
        if not pred_answers:
            return ""
        return pred_answers[0]
    elif dataset_name == 'winogrande':
        sentence_ = sentence.strip()
        pred_answers = re.findall(r'option1|option2', sentence_)
        if not pred_answers:
            return ""
        return pred_answers[0]
    
def load_commonsense_dataset(dataset_name):
    dataset = load_data(dataset_name)
    instructions = [data.get('instruction') for data in dataset]
    prompts = [generate_prompt(instruction) for instruction in instructions]
    answers = [data.get('answer') for data in dataset]
    return prompts, answers

def generate_prompt(instruction, input=None):
    if input:
        return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

                ### Instruction:
                {instruction}

                ### Input:
                {input}

                ### Response:
                """  # noqa: E501
    else:
        return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request. 

                ### Instruction:
                {instruction}

                ### Response:
                """  # noqa: E501

def load_data(dataset_name) -> list:
    """
    read data from dataset file
    Args:
        args:

    Returns:

    """
    file_path = f'./dataset/commonsense/{dataset_name}/test.json'
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"can not find dataset file : {file_path}")
    json_data = json.load(open(file_path, 'r'))
    return json_data