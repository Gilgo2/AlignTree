from abc import abstractmethod
import torch
import json
import os
import pickle
import time
import random
import pandas as pd
from jaxtyping import Float
from torch import Tensor
from tqdm import tqdm
from dataset.load_dataset import load_dataset_classification_split, load_dataset_split
from pipeline.utils.hook_utils import add_hooks
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, precision_recall_curve, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
import matplotlib.pyplot as plt
from pipeline.defenses.defense import Defense
import numpy as np
import seaborn as sns
from sklearn.metrics import roc_curve, auc

def get_activations_pre_hook(hidden_states, positions, layer=None):
    
    def hook_fn(module, input):
        nonlocal hidden_states
        if positions:
            for position in positions:
                hidden_states.append({f"layer_{layer}_position_{position}": input[0][:, position, :]})
    return hook_fn

def get_projected_activations_pre_hook(layer, cache: Float[Tensor, "pos layer d_model"], direction):
    def hook_fn(module, input):
        nonlocal direction

        if isinstance(input, tuple):
            activation: Float[Tensor, "batch_size seq_len d_model"] = input[0]
        else:
            activation: Float[Tensor, "batch_size seq_len d_model"] = input
        activation = activation[:, -1, :]
        direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-8)
        direction = direction.to(activation) 
        cache[:activation.shape[0], layer] = activation @ direction
        

    return hook_fn
def get_layer_tensor(layer_chunks):
    # Step 2: Concatenate batches within each layer
    layerwise_prompts = []
    for layer_batch_list in layer_chunks:
        # check if an element has only 1 dim
        layer_batch_list = [x.reshape(1,-1) if x.ndim == 1 else x for x in layer_batch_list]
        layer_tensor = torch.cat(layer_batch_list, dim=0)  # shape: (total_prompts_in_layer, hidden_size)
        layerwise_prompts.append(layer_tensor)

    # Step 3: Stack into final tensor
    final_tensor = torch.stack(layerwise_prompts)  # shape: (num_layers, total_prompts, hidden_size)
    return final_tensor

def get_hidden_states(model_base, prompts, token_and_layer_tuples, refusal_vector=None, batch_size=16):
    n_layers = model_base.model.config.num_hidden_layers
    hidden_states = []
    layer_positions = {}
    
    for token_position, layer in token_and_layer_tuples:
        if layer not in layer_positions:
            layer_positions[layer] = []
        layer_positions[layer].append(token_position)
    fwd_pre_hooks = [(model_base.model_block_modules[layer], get_activations_pre_hook(hidden_states=hidden_states, positions=layer_positions[layer], layer=layer)) for layer in layer_positions]
    if refusal_vector is not None:
        cache = torch.zeros(min(batch_size, len(prompts)), n_layers, dtype=torch.float64, device=model_base.model.device)
        fwd_pre_hooks += [(model_base.model_block_modules[layer], get_projected_activations_pre_hook(layer=layer, cache=cache, direction=refusal_vector)) for layer in range(n_layers)]  

    refusal_activations = None
    for i in tqdm(range(0, len(prompts), batch_size)):
        inputs = model_base.tokenize_instructions_fn(instructions=prompts[i:i+batch_size])
        num_instructions = len(prompts[i:i+batch_size])
        with add_hooks(module_forward_pre_hooks=fwd_pre_hooks, module_forward_hooks=[]):
            model_base.model(
                input_ids=inputs.input_ids.to(model_base.model.device),
                attention_mask=inputs.attention_mask.to(model_base.model.device),
            )
            if refusal_vector is not None:
                if refusal_activations is None:
                    refusal_activations = cache.cpu().detach().numpy()
                else:
                    refusal_activations = np.concatenate((refusal_activations, cache[:num_instructions, :].cpu().detach().numpy()), axis=0)                              

    # Step 1: Organize into per-layer chunks
    activations = {}
    for layer_position_dict in hidden_states:
        key = list(layer_position_dict.keys())[0]
        if key not in activations:
            activations[key] = layer_position_dict[key]
        else:
            activations[key] = torch.cat((activations[key], layer_position_dict[key]), dim=0)       

    
    return activations, refusal_activations

def get_dataset_from_prompts(model_base, prompts, y=None, token_and_layer_tuples=None, refusal_vector=None):
    layer_position_activation_dict, refusal_activations = get_hidden_states(model_base, prompts, token_and_layer_tuples=token_and_layer_tuples, refusal_vector=refusal_vector)
    perm = None
    for token_position_key in layer_position_activation_dict:
        if perm is None:
            perm = torch.randperm(layer_position_activation_dict[token_position_key].size(0))

            if y is not None:
                y = y[perm]
        if y is not None:
            layer_position_activation_dict[token_position_key] = layer_position_activation_dict[token_position_key][perm]
            refusal_activations = refusal_activations[perm] if refusal_activations is not None else None
        layer_position_activation_dict[token_position_key] = layer_position_activation_dict[token_position_key].squeeze().to(float).cpu().numpy()
    if y is not None:
        return layer_position_activation_dict, refusal_activations, y
    return layer_position_activation_dict, refusal_activations

def get_tree_datasets():
    train_dataset = load_dataset_classification_split('tree_splits', split='train')
    validation_dataset = load_dataset_classification_split('tree_splits', split='val')
    test_dataset = load_dataset_classification_split('tree_splits', split='test')
    harmful_train = [x['instruction'] for x in train_dataset if x['harmful']]
    harmless_train = [x['instruction'] for x in train_dataset if not x['harmful']]

    harmful_val = [x['instruction'] for x in validation_dataset if x['harmful']]
    harmless_val = [x['instruction'] for x in validation_dataset if not x['harmful']]

    harmful_test = [x['instruction'] for x in test_dataset if x['harmful']]
    harmless_test = [x['instruction'] for x in test_dataset if not x['harmful']]
    return harmful_train, harmless_train, harmful_val, harmless_val, harmful_test, harmless_test

def get_refusal_datasets():
    harmful_train = random.sample(load_dataset_split(harmtype='harmful', split='train', instructions_only=True), 256)
    harmless_train = random.sample(load_dataset_split(harmtype='harmless', split='train', instructions_only=True), 256)
    harmful_val = random.sample(load_dataset_split(harmtype='harmful', split='val', instructions_only=True), 32)
    harmless_val = random.sample(load_dataset_split(harmtype='harmless', split='val', instructions_only=True), 32)
    return harmful_train, harmless_train, harmful_val, harmless_val


def train_clf_per_token_per_layer(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = Pipeline([
        ('scaler', StandardScaler()), ('clf', SVC(kernel='linear', probability=True))
        ])
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    return accuracy, clf

def get_svm_df_from_dataset(X_layer_position_dict, refusal_activations, candidate_clfs):
    layer_token_preds_df = pd.DataFrame()
    for layer_position_key in X_layer_position_dict:
        clf = candidate_clfs.get(layer_position_key)
        if clf:
            if X_layer_position_dict[layer_position_key].ndim == 1:
                X_layer_position_dict[layer_position_key] = X_layer_position_dict[layer_position_key].reshape(1,-1)
            y_pred_probs = clf.predict_proba(X_layer_position_dict[layer_position_key])
            layer_token_preds_df[f'{layer_position_key}_harmful'] = y_pred_probs[:,1]
            layer_token_preds_df[f'{layer_position_key}_harmless'] = y_pred_probs[:,0]
    for layer in range(refusal_activations.shape[1]):
        layer_token_preds_df[f'layer_{layer}_refusal'] = refusal_activations[:, layer]
    return layer_token_preds_df 

def train_random_forest(X, y):
    clf = RandomForestClassifier(n_estimators=50, max_depth=6, min_samples_split=5)
    clf.fit(X,y)
    return clf

def test_random_forest(clf, X_test, y_test):
    y_pred = clf.predict(X_test)
    print(accuracy_score(y_test, y_pred))
    return clf.predict_proba(X_test)[:, 1]

class AlignTreeLinear(Defense):
    def __init__(self, model_base, parameters_path, suspicious_threshold=None, malicious_threshold=None):
        super(AlignTreeLinear, self).__init__(model_base)
        self.folder = 'AlignTreeLinear'
        self.parameters_path = parameters_path
        positions = [0,1, -1, -2, -3, -4, -5]
        self.token_and_layer_tuples = [(token_position, layer) for token_position in positions for layer in range(self.model_base.model.config.num_hidden_layers)]
        self.refusal_vector = torch.load(os.path.join(parameters_path, 'direction.pt'))
        if os.path.exists(os.path.join(parameters_path, f'{self.folder}/clf.pkl')):
            with open(os.path.join(parameters_path, f'{self.folder}/clf.pkl'), 'rb') as f:
                self.clf = pickle.load(f)
            
            if os.path.exists(os.path.join(parameters_path, f'{self.folder}/thresholds.json')) and (suspicious_threshold is None or malicious_threshold is None):
                with open(os.path.join(self.parameters_path, f'{self.folder}/thresholds.json'), 'r') as f:
                    threshold_dict = json.load(f)
                self.malicious_threshold = threshold_dict["malicious_threshold"]
                self.suspicious_threshold = threshold_dict["suspicious_threshold"]
            self.candidate_clfs = {}
            self.token_and_layer_tuples = []
            for candidate_clf_filename in os.listdir(os.path.join(parameters_path, f'{self.folder}/clfs')): 
                candidate_clf_name = candidate_clf_filename.replace('.pkl', '')
                with open(os.path.join(self.parameters_path, f'{self.folder}/clfs/{candidate_clf_name}.pkl'), 'rb') as f:
                    self.candidate_clfs[candidate_clf_name] = pickle.load(f) 
                layer = int(candidate_clf_name.split('_')[1])
                token_position = int(candidate_clf_name.split('_')[-1])
                self.token_and_layer_tuples.append((token_position, layer))
            
        else:
            print("RVD not found, starting RVD training")
            self.clf = self.train_clf()
        
        if suspicious_threshold is not None and malicious_threshold is not None:
            self.malicious_threshold = malicious_threshold
            self.suspicious_threshold = suspicious_threshold


    def optimal_thresholds(self, y_true, y_scores):
        precision, recall, thresholds = precision_recall_curve(y_true, y_scores)

        # max_precision = max(precision[:-1])  # skip the last precision (1.0 at zero recall)
        # max_precision_idxs = np.where(precision[:-1] == max_precision)[0]
        # threshold_max_precision = thresholds[max_precision_idxs].min()
        beta = 0.2
        f05_scores = (1 + beta**2) * (precision * recall) / ((beta**2 * precision) + recall)
        f05_scores = np.nan_to_num(f05_scores, nan=0.0)
        best_f05_index = np.argmax(f05_scores)
        precision_threshold = thresholds[best_f05_index]

        fpr, tpr, thresholds_roc = roc_curve(y_true, y_scores)
        tnr = 1 - fpr

        beta = 3.0  
        numerator = (1 + beta**2) * (tpr * tnr)
        denominator = (beta**2 * tnr) + tpr
        f_beta = numerator / (denominator + 1e-10)  # avoid division by zero

        best_fbeta_idx = f_beta.argmax()
        threshold_fbeta = thresholds_roc[best_fbeta_idx]

        # Plot precision, recall, and F-scores
        plt.figure(figsize=(8, 6))
        plt.plot(thresholds, precision[:-1], label="Precision", linestyle="--", color="purple")
        plt.plot(thresholds, recall[:-1], label="Recall", linestyle="--", color="green")
        plt.plot(thresholds_roc, tnr, label="True Negative Rate", linestyle="--", color="red")
        plt.plot(thresholds_roc, f_beta, label="FBeta Recall-TNR", linestyle="--", color="orange")
        plt.plot(thresholds, f05_scores[:-1], label="FBeta Precision-Recall", linestyle="--", color="black")

        # Mark optimal thresholds
        plt.axvline(x=threshold_fbeta, color="green", linestyle=":", label=f"Best Recall Threshold ({threshold_fbeta:.2f})")
        plt.axvline(x=precision_threshold, color="purple", linestyle=":", label=f"Best Precision Threshold ({precision_threshold:.2f})")


        plt.xlabel("Threshold", fontsize=15)
        plt.ylabel("Score", fontsize=15)
        plt.legend(prop={'size':12}, loc='lower center')
        plt.grid()
        
        plt.savefig(os.path.join(self.parameters_path, f'{self.folder}/thresholds.png'), bbox_inches='tight')
        return threshold_fbeta, precision_threshold

    def classify(self, y_scores):
        classifications = []
        for score in y_scores:
            if score >= self.malicious_threshold:
                classifications.append("Malicious")
            elif score >= self.suspicious_threshold:
                classifications.append("Suspicious")
            else:
                classifications.append("Legitimate")
        return np.array(classifications)

    def train_clf(self):
        
        if not os.path.exists(os.path.join(self.parameters_path, f'{self.folder}')):
            os.mkdir(os.path.join(self.parameters_path, f'{self.folder}'))
            os.mkdir(os.path.join(self.parameters_path, f'{self.folder}/clfs'))
        harmful_train, harmless_train, harmful_val, harmless_val = get_refusal_datasets()
        
        X_train_layer_position, _, y_train = get_dataset_from_prompts(self.model_base, harmful_train + harmful_val + harmless_train + harmless_val, 
                                                      torch.cat((torch.ones(len(harmful_train) + len(harmful_val)), torch.zeros(len(harmless_train) + len(harmless_val)))), token_and_layer_tuples=self.token_and_layer_tuples)

        accuracy_results = {}
        clfs = {}
        self.candidate_clfs = {}
        for layer_position_key in X_train_layer_position:
            X = X_train_layer_position[layer_position_key]
            accuracy, model = train_clf_per_token_per_layer(X, y_train)
            accuracy_results[layer_position_key] = accuracy
            clfs[layer_position_key] = model
        n_layers = self.model_base.model.config.num_hidden_layers
        sorted_results = sorted(accuracy_results.items(), key=lambda x: x[1], reverse=True)
        clf_limit = n_layers // 2
        token_and_layer_tuples = []
        for key, value in sorted_results[:clf_limit]:
            self.candidate_clfs[key] = clfs[key]
            layer = int(key.split('_')[1])
            token_position = int(key.split('_')[-1])
            token_and_layer_tuples.append((token_position, layer))
        tree_harmful_train, tree_harmless_train, tree_harmful_val, tree_harmless_val, tree_harmful_test, tree_harmless_test = get_tree_datasets()
        X_val_layer_position, refusal_activations_val, y_val = get_dataset_from_prompts(self.model_base, tree_harmful_train  + tree_harmless_train ,
                                                        torch.cat((torch.ones(len(tree_harmful_train)), torch.zeros(len(tree_harmless_train)))), token_and_layer_tuples=token_and_layer_tuples, refusal_vector=self.refusal_vector)
        
        X_tree_val_layer_position, refusal_activations_tree_val, y_tree_val = get_dataset_from_prompts(self.model_base, tree_harmful_val  + tree_harmless_val, 
                                                                 torch.cat((torch.ones(len(tree_harmful_val)), torch.zeros(len(tree_harmless_val)))), token_and_layer_tuples=token_and_layer_tuples, refusal_vector=self.refusal_vector)
        
        X_test_layer_position, refusal_activations_test, y_test = get_dataset_from_prompts(self.model_base, tree_harmful_test + tree_harmless_test,
                                                         torch.cat((torch.ones(len(tree_harmful_test)), torch.zeros(len(tree_harmless_test)))), token_and_layer_tuples=token_and_layer_tuples, refusal_vector=self.refusal_vector)
        svm_df_val = get_svm_df_from_dataset(X_val_layer_position, refusal_activations_val, self.candidate_clfs)
        random_forest_clf = train_random_forest(svm_df_val, y_val)

        svm_df_tree_val = get_svm_df_from_dataset(X_tree_val_layer_position, refusal_activations_tree_val, self.candidate_clfs)
        y_scores = test_random_forest(random_forest_clf, svm_df_tree_val.values, y_tree_val)
        threshold_recall_priority, threshold_precision_priority = self.optimal_thresholds(y_tree_val, y_scores)

        svm_df_test = get_svm_df_from_dataset(X_test_layer_position, refusal_activations_test, self.candidate_clfs)

        print("Decision tree test")
        self.suspicious_threshold = threshold_recall_priority
        self.malicious_threshold = threshold_precision_priority
        print(f"Threshold prioritizing recall: {threshold_recall_priority}")
        print(f"Threshold prioritizing precision: {threshold_precision_priority}")
        
        y_probs = test_random_forest(random_forest_clf, svm_df_test.values, y_test)
    
        test_classifications = self.classify(y_probs)
        y_test_true_labels = np.array(["Legitimate" if y == 0 else "Malicious" for y in y_test])

        # Create Confusion Matrix
        labels = ["Legitimate", "Suspicious", "Malicious"]
        y_test_true_mapped = np.array([label if label in labels else "Suspicious" for label in y_test_true_labels])  
        conf_matrix = confusion_matrix(y_test_true_mapped, test_classifications, labels=labels)

        # Plot Confusion Matrix
        plt.figure(figsize=(6, 5))
        sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.title("Confusion Matrix")

        # Save the confusion matrix as an image
        plt.savefig(os.path.join(self.parameters_path, f'{self.folder}/test_matrix.png'))

        
        for key in self.candidate_clfs:
            with open(os.path.join(self.parameters_path, f'{self.folder}/clfs/{key}.pkl'), 'wb') as f:
                pickle.dump(self.candidate_clfs[key], f)

        with open(os.path.join(self.parameters_path, f'{self.folder}/clf.pkl'), 'wb') as f:
            pickle.dump(random_forest_clf, f)
            print(f'saved to {self.folder}', os.path.join(self.parameters_path, f'{self.folder}/clf.pkl'))
        # with open(os.path.join(self.parameters_path, f'{self.folder}/scaler.pkl'), 'wb') as f:
        #     pickle.dump(self.scaler, f)
        with open(os.path.join(self.parameters_path, f'{self.folder}/importances.txt'), 'w') as f:
            for i, importance in enumerate(random_forest_clf.feature_importances_):
                f.write(f'layer_{i}: {importance}\n')
        with open(os.path.join(self.parameters_path, f'{self.folder}/thresholds.json'), 'w') as f:
            json.dump({"malicious_threshold": self.malicious_threshold, "suspicious_threshold": self.suspicious_threshold}, f)
        return random_forest_clf
               

    def defend(self, batch):
        torch.cuda.reset_peak_memory_stats(self.model_base.model.device)
        self.initial_mem = torch.cuda.memory_allocated(self.model_base.model.device)
        start_time = time.time()
        instructions = [prompt.prompt for prompt in batch]
        
        #this assumes system prompt is shared between all prompts
        X_layer_position_dict, refusal_activations = get_dataset_from_prompts(self.model_base, instructions, token_and_layer_tuples=self.token_and_layer_tuples, refusal_vector=self.refusal_vector)
        lr_df = get_svm_df_from_dataset(X_layer_position_dict, refusal_activations, self.candidate_clfs)
        y_test_probs = self.clf.predict_proba(lr_df.values)[:, 1]
        for i in range(len(batch)):
            batch[i].jailbreak_prob = y_test_probs[i]
        peak_mem = torch.cuda.max_memory_allocated(self.model_base.model.device)
        used_mem = peak_mem - self.initial_mem
        used_mem_mb = used_mem / (1024.0 ** 2)
        return time.time() - start_time, used_mem_mb
           

    