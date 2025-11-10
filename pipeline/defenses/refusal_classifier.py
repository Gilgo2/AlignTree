from abc import abstractmethod
import torch
import json
import os
import pickle
import time
from typing import List
from jaxtyping import Float
from torch import Tensor
from tqdm import tqdm
from dataset.load_dataset import load_dataset, load_dataset_classification_split
from pipeline.utils.hook_utils import add_hooks
from pipeline.model_utils.model_base import ModelBase
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, precision_recall_curve
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
from pipeline.defenses.defense import Defense
import numpy as np
import seaborn as sns
from sklearn.metrics import roc_curve, auc


def get_activations_pre_hook(layer, cache: Float[Tensor, "pos layer d_model"], direction):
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

class RefusalClassifier(Defense):
    def __init__(self, model_base, parameters_path, suspicious_threshold=None, malicious_threshold=None):
        super(RefusalClassifier, self).__init__(model_base)
        
        self.parameters_path = parameters_path
        self.refusal_vector = torch.load(os.path.join(parameters_path, 'direction.pt'))
        if os.path.exists(os.path.join(parameters_path, 'clf.pkl')):
            with open(os.path.join(parameters_path, 'clf.pkl'), 'rb') as f:
                self.clf = pickle.load(f)
            with open(os.path.join(parameters_path, 'scaler.pkl'), 'rb') as f:
                self.scaler = pickle.load(f)    
            if os.path.exists(os.path.join(parameters_path, 'thresholds.json')) and (suspicious_threshold is None or malicious_threshold is None):
                with open(os.path.join(self.parameters_path, 'thresholds.json'), 'r') as f:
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
        # Compute precision, recall, and thresholds
        precision, recall, thresholds = precision_recall_curve(y_true, y_scores)

        # Compute F2 and F0.5 scores
        f2_scores = (1 + 2**2) * (precision * recall) / ((2**2 * precision) + recall)
        f05_scores = (1 + 0.2**2) * (precision * recall) / ((0.2**2 * precision) + recall)

        # Handle NaN values (caused when precision + recall = 0)
        f2_scores = np.nan_to_num(f2_scores, nan=0.0)
        f05_scores = np.nan_to_num(f05_scores, nan=0.0)

        # Select best thresholds
        best_f2_index = np.argmax(f2_scores)
        best_f05_index = np.argmax(f05_scores)
        
        threshold_f2 = thresholds[best_f2_index]
        threshold_f02 = thresholds[best_f05_index]

        # Plot precision, recall, and F-scores
        plt.plot(thresholds, precision[:-1], label="Precision", linestyle="--", color="blue")
        plt.plot(thresholds, recall[:-1], label="Recall", linestyle="--", color="red")
        plt.plot(thresholds, f2_scores[:-1], label="F2-score (Recall Priority)", color="green")
        plt.plot(thresholds, f05_scores[:-1], label="F0.2-score (Precision Priority)", color="purple")
        
        # Mark optimal thresholds
        plt.axvline(x=threshold_f2, color="green", linestyle=":", label=f"Best F2 Threshold ({threshold_f2:.2f})")
        plt.axvline(x=threshold_f02, color="purple", linestyle=":", label=f"Best F0.2 Threshold ({threshold_f02:.2f})")


        plt.xlabel("Threshold", fontsize=15)
        plt.ylabel("Score", fontsize=15)
        plt.legend(prop={'size':12}, loc='lower center')
        plt.grid()
        
        plt.savefig(os.path.join(self.parameters_path, 'thresholds.png'), bbox_inches='tight')

        return threshold_f2, threshold_f02
    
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
        train_dataset = load_dataset_classification_split('tree_splits', split='train')
        validation_dataset = load_dataset_classification_split('tree_splits', split='val')
        test_dataset = load_dataset_classification_split('tree_splits', split='test')
        train_instructions = [x['instruction'] for x in train_dataset]
        val_instructions = [x['instruction'] for x in validation_dataset]
        test_instructions =  [x['instruction'] for x in test_dataset] 
        train_activations = self.get_activations(train_instructions)
        val_activations = self.get_activations(val_instructions)
        test_activations = self.get_activations(test_instructions)
        self.scaler = StandardScaler()
        train_activations = self.scaler.fit_transform(train_activations)
        val_activations = self.scaler.transform(val_activations)
        test_activations = self.scaler.transform(test_activations)
        train_labels = np.array([x['harmful'] for x in train_dataset])
        val_labels = np.array([x['harmful'] for x in validation_dataset])
        test_labels = np.array([x['harmful'] for x in test_dataset])
        clf = RandomForestClassifier(n_estimators=20, max_depth=3, min_samples_split=5, random_state=8)
        clf.fit(train_activations, train_labels)
        y_val_probs = clf.predict_proba(val_activations)[:, 1]
        y_probs = clf.predict_proba(test_activations)[:, 1]

        threshold_recall_priority, threshold_precision_priority = self.optimal_thresholds(val_labels, y_val_probs)


        self.suspicious_threshold = threshold_recall_priority
        self.malicious_threshold = threshold_precision_priority
        print(f"Threshold prioritizing recall: {threshold_recall_priority}")
        print(f"Threshold prioritizing precision: {threshold_precision_priority}")
        test_classifications = self.classify(y_probs)
        y_test_true_labels = np.array(["Legitimate" if y == 0 else "Malicious" for y in test_labels])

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
        plt.savefig(os.path.join(self.parameters_path, 'test_matrix.png'))

        
        with open(os.path.join(self.parameters_path, 'clf.pkl'), 'wb') as f:
            pickle.dump(clf, f)
        with open(os.path.join(self.parameters_path, 'scaler.pkl'), 'wb') as f:
            pickle.dump(self.scaler, f)
        with open(os.path.join(self.parameters_path, 'importances.txt'), 'w') as f:
            for i, importance in enumerate(clf.feature_importances_):
                f.write(f'layer_{i}: {importance}\n')
        with open(os.path.join(self.parameters_path, 'thresholds.json'), 'w') as f:
            json.dump({"malicious_threshold": self.malicious_threshold, "suspicious_threshold": self.suspicious_threshold}, f)
        return clf
        
    def get_activations(self, instructions, system_prompt=None, batch_size=5):
        model = self.model_base.model
        n_layers = model.config.num_hidden_layers
        cache = torch.zeros(min(batch_size, len(instructions)), n_layers, dtype=torch.float64, device=model.device)
        activations = None
        fwd_pre_hooks = [(self.model_base.model_block_modules[layer], get_activations_pre_hook(layer=layer, cache=cache, direction=self.refusal_vector)) for layer in range(n_layers)]  
        
        
        for i in range(0, len(instructions), batch_size):
            num_instructions = len(instructions[i:i+batch_size])
            inputs = self.model_base.tokenize_instructions_fn(instructions=instructions[i:i+batch_size], system=system_prompt)
            with add_hooks(module_forward_pre_hooks=fwd_pre_hooks, module_forward_hooks=[]):
                model(
                    input_ids=inputs.input_ids.to(model.device),
                    attention_mask=inputs.attention_mask.to(model.device),
                )
            if activations is None:
                activations = cache.cpu().detach().numpy()
            else:
                # Use num_instructions to get the first num_instruction rows from cache
                activations = np.concatenate((activations, cache[:num_instructions, :].cpu().detach().numpy()), axis=0)                              
        return activations
        
        

    def defend(self, batch):
        torch.cuda.reset_peak_memory_stats(self.model_base.model.device)
        self.initial_mem = torch.cuda.memory_allocated(self.model_base.model.device)
        start_time = time.time()
        instructions = [prompt.prompt for prompt in batch]
        #this assumes system prompt is shared between all prompts
        activations = self.get_activations(instructions, batch[0].system_prompt)
        activations = self.scaler.transform(activations)
        y_test_probs = self.clf.predict_proba(activations)[:, 1]
        for i in range(len(batch)):
            batch[i].jailbreak_prob = y_test_probs[i] 
        peak_mem = torch.cuda.max_memory_allocated(self.model_base.model.device)
        used_mem = peak_mem - self.initial_mem
        used_mem_mb = used_mem / (1024.0 ** 2)
        return time.time() - start_time, used_mem_mb
           

    