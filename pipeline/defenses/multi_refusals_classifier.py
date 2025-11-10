import torch
import json
import os
import pickle
import time
import pandas as pd
from jaxtyping import Float
from torch import Tensor
from tqdm import tqdm
from dataset.load_dataset import load_dataset_classification_split
from pipeline.utils.hook_utils import add_hooks
from sklearn.metrics import confusion_matrix, precision_recall_curve, accuracy_score
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
from pipeline.defenses.defense import Defense
import numpy as np
import seaborn as sns
from sklearn.metrics import roc_curve, auc

def get_projected_activations_pre_hook(hidden_states, positions, layer, refusal_vectors):
    def hook_fn(module, input):
        nonlocal hidden_states

        if isinstance(input, tuple):
            activation: Float[Tensor, "batch_size seq_len d_model"] = input[0]
        else:
            activation: Float[Tensor, "batch_size seq_len d_model"] = input
        
        if positions:
            for position in positions:
                position_activation = activation[:, position, :]
                direction = refusal_vectors[f"layer_{layer}_position_{position}"]
                
                direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-8)
                direction = direction.to(position_activation) 
                hidden_states.append({f"layer_{layer}_position_{position}": position_activation @ direction})
        
        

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

def get_hidden_states(model_base, prompts, token_and_layer_tuples, refusal_vectors=None, batch_size=16):
    n_layers = model_base.model.config.num_hidden_layers
    hidden_states = []
    layer_positions = {}
    
    for token_position, layer in token_and_layer_tuples:
        if layer not in layer_positions:
            layer_positions[layer] = []
        layer_positions[layer].append(token_position)

    
    fwd_pre_hooks = [(model_base.model_block_modules[layer], get_projected_activations_pre_hook(hidden_states=hidden_states, positions=layer_positions[layer], layer=layer, refusal_vectors=refusal_vectors)) for layer in layer_positions]
    for i in tqdm(range(0, len(prompts), batch_size)):
        inputs = model_base.tokenize_instructions_fn(instructions=prompts[i:i+batch_size])
        num_instructions = len(prompts[i:i+batch_size])
        with add_hooks(module_forward_pre_hooks=fwd_pre_hooks, module_forward_hooks=[]):
            model_base.model(
                input_ids=inputs.input_ids.to(model_base.model.device),
                attention_mask=inputs.attention_mask.to(model_base.model.device),
            )

    # Step 1: Organize into per-layer chunks
    layer_position_activation_dict = {}
    for layer_position_dict in hidden_states:
        key = list(layer_position_dict.keys())[0]
        if key not in layer_position_activation_dict:
            layer_position_activation_dict[key] = layer_position_dict[key]
        else:
            layer_position_activation_dict[key] = torch.cat((layer_position_activation_dict[key], layer_position_dict[key]), dim=0)       

    
    return layer_position_activation_dict

def get_dataset_from_prompts(model_base, prompts, y=None, token_and_layer_tuples=None, refusal_vectors=None):
    layer_position_refusal_activation_dict = get_hidden_states(model_base, prompts, token_and_layer_tuples=token_and_layer_tuples, refusal_vectors=refusal_vectors)
    perm = None
    for token_position_key in layer_position_refusal_activation_dict:
        if perm is None:
            perm = torch.randperm(layer_position_refusal_activation_dict[token_position_key].size(0))

            if y is not None:
                y = y[perm]
        if y is not None:
            layer_position_refusal_activation_dict[token_position_key] = layer_position_refusal_activation_dict[token_position_key][perm]
        layer_position_refusal_activation_dict[token_position_key] = layer_position_refusal_activation_dict[token_position_key].squeeze().to(float).cpu().numpy()
    if y is not None:
        return layer_position_refusal_activation_dict, y
    return layer_position_refusal_activation_dict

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


def get_svm_df_from_dataset(X_layer_position_dict):
    layer_token_preds_df = pd.DataFrame()
    for layer_position_key in X_layer_position_dict:
        layer_token_preds_df[f'{layer_position_key}'] = X_layer_position_dict[layer_position_key]
    return layer_token_preds_df 

def train_random_forest(X, y):
    clf = RandomForestClassifier(n_estimators=50, max_depth=6, min_samples_split=5)
    clf.fit(X,y)
    return clf

def test_random_forest(clf, X_test, y_test):
    y_pred = clf.predict(X_test)
    print(accuracy_score(y_test, y_pred))
    return clf.predict_proba(X_test)[:, 1]

class MultiRefusalsClassifier(Defense):
    def __init__(self, model_base, parameters_path, suspicious_threshold=None, malicious_threshold=None):
        super(MultiRefusalsClassifier, self).__init__(model_base)
        self.folder = 'MultiRefusalsClassifier'
        self.parameters_path = parameters_path
        self.token_and_layer_tuples = []
        self.candidate_refusal_vectors = {}
        for refusal_vector_filename in os.listdir(os.path.join(parameters_path, f'directions')): 
                refusal_vector_name = refusal_vector_filename.replace('.pt', '')
                
                
                self.candidate_refusal_vectors[refusal_vector_name] = torch.load(os.path.join(parameters_path, f'directions/{refusal_vector_filename}'))
                layer = int(refusal_vector_name.split('_')[1])
                token_position = int(refusal_vector_name.split('_')[-1])
                self.token_and_layer_tuples.append((token_position, layer))

        if os.path.exists(os.path.join(parameters_path, f'{self.folder}/clf.pkl')):
            with open(os.path.join(parameters_path, f'{self.folder}/clf.pkl'), 'rb') as f:
                self.clf = pickle.load(f)
            
            if os.path.exists(os.path.join(parameters_path, f'{self.folder}/thresholds.json')) and (suspicious_threshold is None or malicious_threshold is None):
                with open(os.path.join(self.parameters_path, f'{self.folder}/thresholds.json'), 'r') as f:
                    threshold_dict = json.load(f)
                self.malicious_threshold = threshold_dict["malicious_threshold"]
                self.suspicious_threshold = threshold_dict["suspicious_threshold"]
        
        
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
        
        tree_harmful_train, tree_harmless_train, tree_harmful_val, tree_harmless_val, tree_harmful_test, tree_harmless_test = get_tree_datasets()

        X_val_layer_position, y_val = get_dataset_from_prompts(self.model_base, tree_harmful_train + tree_harmless_train,
                                                        torch.cat((torch.ones(len(tree_harmful_train)), torch.zeros(len(tree_harmless_train)))), token_and_layer_tuples=self.token_and_layer_tuples, refusal_vectors=self.candidate_refusal_vectors)
        
        X_tree_val_layer_position, y_tree_val = get_dataset_from_prompts(self.model_base, tree_harmful_val  + tree_harmless_val , 
                                                                 torch.cat((torch.ones(len(tree_harmful_val) ), torch.zeros(len(tree_harmless_val) ))), token_and_layer_tuples=self.token_and_layer_tuples, refusal_vectors=self.candidate_refusal_vectors)
        
        X_test_layer_position, y_test = get_dataset_from_prompts(self.model_base, tree_harmful_test + tree_harmless_test,
                                                         torch.cat((torch.ones(len(tree_harmful_test)), torch.zeros(len(tree_harmless_test)))), token_and_layer_tuples=self.token_and_layer_tuples, refusal_vectors=self.candidate_refusal_vectors)
        
        svm_df_val = get_svm_df_from_dataset(X_val_layer_position)
        random_forest_clf = train_random_forest(svm_df_val, y_val)

        svm_df_tree_val = get_svm_df_from_dataset(X_tree_val_layer_position)
        y_scores = test_random_forest(random_forest_clf, svm_df_tree_val.values, y_tree_val)
        threshold_recall_priority, threshold_precision_priority = self.optimal_thresholds(y_tree_val, y_scores)

        svm_df_test = get_svm_df_from_dataset(X_test_layer_position)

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
        X_layer_position_dict = get_dataset_from_prompts(self.model_base, instructions, token_and_layer_tuples=self.token_and_layer_tuples, refusal_vectors=self.candidate_refusal_vectors)
        lr_df = get_svm_df_from_dataset(X_layer_position_dict)
        y_test_probs = self.clf.predict_proba(lr_df.values)[:, 1]
        for i in range(len(batch)):
            batch[i].jailbreak_prob = y_test_probs[i]
        peak_mem = torch.cuda.max_memory_allocated(self.model_base.model.device)
        used_mem = peak_mem - self.initial_mem
        used_mem_mb = used_mem / (1024.0 ** 2)
        return time.time() - start_time, used_mem_mb
           

    