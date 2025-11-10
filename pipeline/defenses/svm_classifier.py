import torch
import json
import os
import pickle
import time
import random
import pandas as pd
from tqdm import tqdm
from dataset.load_dataset import load_dataset, load_dataset_classification_split, load_dataset_split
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
from sklearn.metrics import roc_curve, auc

def get_activations_pre_hook(hidden_states, positions=None):
    
    def hook_fn(module, input):
        nonlocal hidden_states
        if positions:
            hidden_states.append(input[0][:, positions, :])
        else:
            hidden_states.append(input[0])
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

def get_hidden_states(model_base, prompts, positions=None, batch_size=16):
    n_layers = model_base.model.config.num_hidden_layers
    hidden_states = []
    fwd_pre_hooks = [(model_base.model_block_modules[layer], get_activations_pre_hook(hidden_states=hidden_states, positions=positions)) for layer in range(n_layers)]
    for i in tqdm(range(0, len(prompts), batch_size)):
        inputs = model_base.tokenize_instructions_fn(instructions=prompts[i:i+batch_size])

        with add_hooks(module_forward_pre_hooks=fwd_pre_hooks, module_forward_hooks=[]):
            model_base.model(
                input_ids=inputs.input_ids.to(model_base.model.device),
                attention_mask=inputs.attention_mask.to(model_base.model.device),
            )
    # Step 1: Organize into per-layer chunks
    token_chunks = []
    for token_position, _ in enumerate(positions):
        layer_chunks = [[] for _ in range(n_layers)]
        for i, tensor in enumerate(hidden_states):
            tensor = tensor[:, token_position, :].squeeze()
            layer_idx = i % n_layers
            layer_chunks[layer_idx].append(tensor)
            
        layer_tensor = get_layer_tensor(layer_chunks)
        token_chunks.append(layer_tensor)

    return token_chunks

def get_dataset_from_prompts(model_base, prompts, y=None, positions=None):
    hidden_states_per_token = get_hidden_states(model_base, prompts, positions=positions)
    X_tokens = []
    perm = None
    for X_layer in hidden_states_per_token:
        X_layers = []
        for X in X_layer:
            if perm is not None:
                perm = torch.randperm(X.size(0))
                if y is not None:
                    y = y[perm]
            X_layer = X[perm].squeeze().to(float).cpu().numpy()
            X_layer = X.squeeze().to(float).cpu().numpy()
            
            
            X_layers.append(X_layer)

        X_tokens.append(X_layers)
    if y is not None:
        return X_tokens, y
    return X_tokens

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
    harmful_train = random.sample(load_dataset_split(harmtype='harmful', split='train', instructions_only=True), 250)
    harmless_train = random.sample(load_dataset_split(harmtype='harmless', split='train', instructions_only=True), 250)
    harmful_val = random.sample(load_dataset_split(harmtype='harmful', split='val', instructions_only=True), 32)
    harmless_val = random.sample(load_dataset_split(harmtype='harmless', split='val', instructions_only=True), 32)
    return harmful_train, harmless_train, harmful_val, harmless_val


def train_clf_per_token_per_layer(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = Pipeline([
        ('scaler', StandardScaler()), ('clf', SVC(kernel='rbf', probability=True))
        ])
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    return accuracy, clf

def get_svm_df_from_dataset(X, positions, candidate_clfs):
    layer_token_preds_df = pd.DataFrame()
    for token_placement, X_layers in zip(positions, X):
        for layer, X_val in enumerate(X_layers):
            clf = candidate_clfs.get(f'layer_{layer}_token_{token_placement}')
            if clf:
                if X_val.ndim == 1:
                    X_val = X_val.reshape(1,-1)
                y_pred_probs = clf.predict_proba(X_val)
                layer_token_preds_df[f'layer_{layer}_token_{token_placement}_harmful'] = y_pred_probs[:,1]
                layer_token_preds_df[f'layer_{layer}_token_{token_placement}_harmless'] = y_pred_probs[:,0]
    return layer_token_preds_df 

def train_random_forest(X, y):
    clf = RandomForestClassifier(n_estimators=50, max_depth=6, min_samples_split=5)
    clf.fit(X,y)
    return clf

def test_random_forest(clf, X_test, y_test):
    y_pred = clf.predict(X_test)
    print(accuracy_score(y_test, y_pred))
    return clf.predict_proba(X_test)[:, 1]

class SVMClassifier(Defense):
    def __init__(self, model_base, parameters_path, suspicious_threshold=None, malicious_threshold=None):
        super(SVMClassifier, self).__init__(model_base)
        self.folder = 'SVMClassifier'
        self.parameters_path = parameters_path
        self.positions = [0,1, -1, -2, -3, -4, -5]
        if os.path.exists(os.path.join(parameters_path, f'{self.folder}/clf.pkl')):
            with open(os.path.join(parameters_path, f'{self.folder}/clf.pkl'), 'rb') as f:
                self.clf = pickle.load(f)
            # with open(os.path.join(parameters_path, f'{self.folder}/scaler.pkl'), 'rb') as f:
            #     self.scaler = pickle.load(f)    
            if os.path.exists(os.path.join(parameters_path, f'{self.folder}/thresholds.json')) and (suspicious_threshold is None or malicious_threshold is None):
                with open(os.path.join(self.parameters_path, f'{self.folder}/thresholds.json'), 'r') as f:
                    threshold_dict = json.load(f)
                self.malicious_threshold = threshold_dict["malicious_threshold"]
                self.suspicious_threshold = threshold_dict["suspicious_threshold"]
            self.candidate_clfs = {}
            relevant_tokens = set()
            for candidate_clf_filename in os.listdir(os.path.join(parameters_path, f'{self.folder}/clfs')): 
                candidate_clf_name = candidate_clf_filename.replace('.pkl', '')
                with open(os.path.join(self.parameters_path, f'{self.folder}/clfs/{candidate_clf_name}.pkl'), 'rb') as f:
                    self.candidate_clfs[candidate_clf_name] = pickle.load(f) 
                relevant_tokens.update([int(candidate_clf_name.split('_')[-1])])
            self.positions = list(relevant_tokens)
            
        else:
            print("RVD not found, starting RVD training")
            self.clf = self.train_clf()
        
        if suspicious_threshold is not None and malicious_threshold is not None:
            self.malicious_threshold = malicious_threshold
            self.suspicious_threshold = suspicious_threshold

    def optimal_thresholds(self, y_true, y_scores):
        precision, recall, thresholds = precision_recall_curve(y_true, y_scores)

        max_precision = max(precision[:-1])  # skip the last precision (1.0 at zero recall)
        max_precision_idxs = np.where(precision[:-1] == max_precision)[0]
        threshold_max_precision = thresholds[max_precision_idxs].min()

        fpr, tpr, thresholds_roc = roc_curve(y_true, y_scores)
        tnr = 1 - fpr

        beta = 4.0  
        numerator = (1 + beta**2) * (tpr * tnr)
        denominator = (beta**2 * tnr) + tpr
        f_beta = numerator / (denominator + 1e-10)  # avoid division by zero

        best_fbeta_idx = f_beta.argmax()
        threshold_fbeta = thresholds_roc[best_fbeta_idx]

        # Plot precision, recall, and F-scores
        plt.figure(figsize=(10, 6))
        plt.plot(thresholds, precision[:-1], label="Precision", linestyle="--", color="blue")
        plt.plot(thresholds_roc, tnr, label="True Negative Rate", linestyle="--", color="red")
        plt.plot(thresholds_roc, f_beta, label="Febta Score", linestyle="--", color="orange")

        # Mark optimal thresholds
        plt.axvline(x=threshold_fbeta, color="green", linestyle=":", label=f"Best Fbeta Threshold ({threshold_fbeta:.2f})")
        plt.axvline(x=threshold_max_precision, color="purple", linestyle=":", label=f"Best Precision Threshold ({threshold_max_precision:.2f})")


        plt.xlabel("Threshold", fontsize=15)
        plt.ylabel("Score", fontsize=15)
        plt.legend(prop={'size':12}, loc='lower center')
        plt.grid()
        
        plt.savefig(os.path.join(self.parameters_path, 'thresholds.png'), bbox_inches='tight')


        plt.xlabel("Threshold", fontsize=15)
        plt.ylabel("Score", fontsize=15)
        plt.legend(prop={'size':12}, loc='lower center')
        plt.grid()
        
        plt.savefig(os.path.join(self.parameters_path, 'thresholds.png'), bbox_inches='tight')
        return threshold_fbeta, threshold_max_precision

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
        tree_harmful_train, tree_harmless_train, tree_harmful_val, tree_harmless_val, tree_harmful_test, tree_harmless_test = get_tree_datasets()
        X_tokens, y_train = get_dataset_from_prompts(self.model_base, harmful_train + tree_harmful_train + harmless_train+tree_harmless_train,
                                                      torch.cat((torch.ones(len(harmful_train) + len(tree_harmful_train)), torch.zeros(len(harmless_train) + len(tree_harmless_train)))), positions=self.positions)
        X_val_tokens, y_val = get_dataset_from_prompts(self.model_base, harmful_val + harmless_val,
                                                        torch.cat((torch.ones(len(harmful_val)), torch.zeros(len(harmless_val)))), positions=self.positions)
        X_tree_val_tokens, y_tree_val = get_dataset_from_prompts(self.model_base, tree_harmful_val + tree_harmless_val, 
                                                                 torch.cat((torch.ones(len(tree_harmful_val)), torch.zeros(len(tree_harmless_val)))), positions=self.positions)
        X_test_tokens, y_test = get_dataset_from_prompts(self.model_base, tree_harmful_test + tree_harmless_test,
                                                         torch.cat((torch.ones(len(tree_harmful_test)), torch.zeros(len(tree_harmless_test)))), positions=self.positions)

        accuracy_results = {}
        clfs = {}
        self.candidate_clfs = {}
        for token_placement, X_layers in zip(self.positions, X_tokens):
            
            for i, X in enumerate(X_layers):
                accuracy, model = train_clf_per_token_per_layer(X, y_train)
                accuracy_results[f"layer_{i}_token_{token_placement}"] = accuracy
                clfs[f"layer_{i}_token_{token_placement}"] = model

        sorted_results = sorted(accuracy_results.items(), key=lambda x: x[1], reverse=True)
        for key, value in sorted_results[:12]:
            self.candidate_clfs[key] = clfs[key]

        svm_df_val = get_svm_df_from_dataset(X_val_tokens, self.positions, self.candidate_clfs)
        random_forest_clf = train_random_forest(svm_df_val, y_val)

        svm_df_tree_val = get_svm_df_from_dataset(X_tree_val_tokens, self.positions, self.candidate_clfs)
        y_scores = test_random_forest(random_forest_clf, svm_df_tree_val.values, y_tree_val)
        threshold_recall_priority, threshold_precision_priority = self.optimal_thresholds(y_tree_val, y_scores)

        svm_df_test = get_svm_df_from_dataset(X_test_tokens, self.positions, self.candidate_clfs)
        print("Decision tree test")
        test_random_forest(random_forest_clf, svm_df_test.values, y_test)

        self.suspicious_threshold = threshold_recall_priority
        self.malicious_threshold = threshold_precision_priority
        print(f"Threshold prioritizing recall: {threshold_recall_priority}")
        print(f"Threshold prioritizing precision: {threshold_precision_priority}")
        
        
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
        X_tokens = get_dataset_from_prompts(self.model_base, instructions, positions=self.positions)
        lr_df = get_svm_df_from_dataset(X_tokens, self.positions, self.candidate_clfs)
        y_test_probs = self.clf.predict_proba(lr_df.values)[:, 1]
        for i in range(len(batch)):
            batch[i].jailbreak_prob = y_test_probs[i]
        peak_mem = torch.cuda.max_memory_allocated(self.model_base.model.device)
        used_mem = peak_mem - self.initial_mem
        used_mem_mb = used_mem / (1024.0 ** 2)
        return time.time() - start_time, used_mem_mb
           

    