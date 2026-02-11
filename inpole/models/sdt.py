import torch
import skorch
import skorch.callbacks as cbs
import sklearn.metrics as metrics
import os
from torch.nn.utils.rnn import PackedSequence, pad_packed_sequence
from skorch.dataset import unpack_data, get_len
from contextlib import contextmanager
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import seaborn as sns
from os.path import join
import warnings
from skorch.utils import to_tensor
from functools import partial
import copy
import torch.nn as nn
from scipy.special import softmax
from .tree import *


ALL_NODE_MODULES = [
    'inner_nodes',
    'leaf_nodes',
    'history_leaf_nodes',
    'observation_leaf_nodes'
]

def save_fig(fig, file):
    fig.savefig(file, bbox_inches='tight')
    plt.close(fig)

def plot_stats(history, ykey, from_batches, ax, **kwargs):
    x, y = [], []
    for h in history:
        if from_batches:
            for hi in h['batches']:
                if ykey in hi:
                     x.append(h['epoch'])
                     y.append(hi[ykey])
        else:
            if ykey in h:
                x.append(h['epoch'])
                y.append(h[ykey])
    no_valid_y = np.isnan(y).all() or np.isinf(y).all()
    if len(y) > 0 and not no_valid_y:
        sns.lineplot(x=x, y=y, ax=ax, **kwargs)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

def plot_save_stats(history, keys, path, name, from_batches=True):
    if not isinstance(keys, list):
        keys = [keys]
    fig, ax = plt.subplots()
    for key in keys:
        plot_stats(history, key, from_batches, ax, label=key)
    ax.legend()
    file = join(path, name + '.pdf')
    save_fig(fig, file)

def seed_torch(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)


class EpochScoring(cbs.EpochScoring):
    # @TODO: Modify `y_pred` in SDT/RDT and remove this class.
    def on_batch_end(self, net, batch, y_pred, training, **kwargs):
        if not self.use_caching or training != self.on_train:
            return
        _, y = unpack_data(batch)
        if y is not None:
            self.y_trues_.append(y)
        if isinstance(y_pred, dict):
            self.y_preds_.append(y_pred['predictions'])
        else:
            self.y_preds_.append(y_pred)

class ClassifierMixin:
    accepted_metrics = {
        'auc': {'lower_is_better': False},
        'auc_macro': {'lower_is_better': False},
        'auc_weighted': {'lower_is_better': False},
        'accuracy': {'lower_is_better': False},
        'balanced_accuracy': {'lower_is_better': False},
        'ece': {'lower_is_better': True},
        'sce': {'lower_is_better': True},
        'brier': {'lower_is_better': True}
    }

    def score(self, X, y, metric='auc', **kwargs):
        if not metric in self.accepted_metrics:
            raise ValueError(
                f"Got invalid metric {metric}. "
                f"Valid metrics are {self.accepted_metrics.keys()}."
            )
        
        if y is None:
            if isinstance(X, torch.utils.data.Dataset):
                dataset = X
            else:
                dataset = self.get_dataset(X)
            y = self.collect_labels_from_dataset(dataset)
        
        if metric == 'auc' or metric == 'auc_macro' or metric == 'auc_weighted':
            yp = self.predict_proba(X)
            if yp.shape[1] == 2:
                yp = yp[:, 1]
            if yp.ndim > 1 and not 'multi_class' in kwargs:
                kwargs['multi_class'] = 'ovr'
            if metric == 'auc_macro' or metric == 'auc_weighted':
                kwargs['average'] = metric.split('_')[-1]
            try:
                return metrics.roc_auc_score(y, yp, **kwargs)
            except ValueError:
                return float('nan')
        
        if metric == 'accuracy':
            yp = self.predict(X)
            return metrics.accuracy_score(y, yp, **kwargs)
        
        if metric == 'balanced_accuracy':
            yp = self.predict(X)
            return metrics.balanced_accuracy_score(y, yp, **kwargs)

        if metric == 'brier':
            if len(self.classes_) > 2:
                # Brier score is not defined for multiclass classification.
                return float('nan')
            else:
                yp = self.predict_proba(X)[:, 1]
                return metrics.brier_score_loss(y, yp, **kwargs)

        # if metric == 'ece':
        #     yp = self.predict_proba(X)
        #     if yp.shape[1] == 2: yp = yp[:, 1]
        #     return ece(y, yp)
        
        # if metric == 'sce':
        #     n_classes = len(self.classes_)
        #     if n_classes == 2:
        #         # SCE is not defined for binary classification.
        #         return float('nan')
        #     else:
        #         y = np.eye(n_classes)[y]
        #         yp = self.predict_proba(X)
        #         return sce(y, yp)
    
    def compute_auc(self, net, X, y, **kwargs):
        return net.score(X, y, metric='auc', **kwargs)

    def compute_auc_macro(self, net, X, y, **kwargs):
        return net.score(X, y, metric='auc_macro', **kwargs)

    def compute_auc_weighted(self, net, X, y, **kwargs):
        return net.score(X, y, metric='auc_weighted', **kwargs)

    def compute_accuracy(self, net, X, y, **kwargs):
        return net.score(X, y, metric='accuracy', **kwargs)

    def compute_ece(self, net, X, y, **kwargs):
        return net.score(X, y, metric='ece', **kwargs)
    
    def compute_sce(self, net, X, y, **kwargs):
        return net.score(X, y, metric='sce', **kwargs)

    def compute_brier(self, net, X, y, **kwargs):
        return net.score(X, y, metric='brier', **kwargs)

    def compute_balanced_accuracy(self, net, X, y, **kwargs):
        return net.score(X, y, metric='balanced_accuracy', **kwargs)


class NeuralNetClassifier(ClassifierMixin, skorch.NeuralNetClassifier):
    prefix_ = ''

    def __init__(
        self,
        results_path,
        *,
        epoch_scoring='auc',
        monitor='auc',
        early_stopping=True,
        patience=5,
        seed=2023,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.results_path = results_path
        self.epoch_scoring = epoch_scoring
        self.monitor = monitor
        self.early_stopping = early_stopping
        self.patience = patience
        self.seed = seed

        self._validate_parameters()

        if epoch_scoring is not None:
            self._add_epoch_scoring_to_callbacks()
        
        if monitor is not None:
            self._add_checkpoint_to_callbacks()

        if early_stopping:
            self._add_early_stopping_to_callbacks()
        
        if seed is not None:
            seed_torch(seed)
    
    def _validate_parameters(self):
        epoch_scorings = [None] + list(self.accepted_metrics)
        if not self.epoch_scoring in epoch_scorings:
            raise ValueError(
                f"Expected epoch_scoring to be in {epoch_scorings}. "
                f"Got {self.epoch_scoring}."
            )
        
        monitors = set([None, 'loss', self.epoch_scoring])
        if not self.monitor in monitors:
            raise ValueError(
                f"Expected monitor to be in {monitors} "
                f"Got {self.monitor}."
            )
        
        if self.early_stopping and self.monitor is None:
            raise ValueError(
                "To enable early stopping, `monitor` must "
                "not be `None`."
            )
    
    @property
    def _keys_ignored(self):
        return 'classes_'

    @property
    def _default_callbacks(self):
        return [
            ('epoch_timer', cbs.EpochTimer()),
            ('train_loss', cbs.PassthroughScoring(name='train_loss', on_train=True)),
            ('valid_loss', cbs.PassthroughScoring(name='valid_loss')),
            ('print_log', cbs.PrintLog(self._keys_ignored))
        ]

    def _add_epoch_scoring_to_callbacks(self):
        scoring = getattr(self, f'compute_{self.epoch_scoring}')
        lower_is_better = self.accepted_metrics[self.epoch_scoring]['lower_is_better']
        kwargs = {
            'scoring': scoring,
            'lower_is_better': lower_is_better,
            'use_caching': True
        }
        train = f'train_{self.epoch_scoring}'
        valid = f'valid_{self.epoch_scoring}'
        callbacks = [
            (train, EpochScoring(name=train, on_train=True, **kwargs)),
            (valid, EpochScoring(name=valid, **kwargs))
        ]
        if self.callbacks is None:
            self.callbacks = callbacks
        else:
            self.callbacks.extend(callbacks)
    
    def _add_checkpoint_to_callbacks(self):
        monitor = f'valid_{self.monitor}_best'
        callback = cbs.Checkpoint(
            monitor=monitor,
            f_params='params.pt',
            f_optimizer=None,
            f_criterion=None,
            f_history='history.json',
            f_pickle=None,
            fn_prefix='best_',
            dirname=self.results_path,
            load_best=True,
            #sink=print
        )
        callback = ('checkpoint', callback)
        if self.callbacks is None:
            self.callbacks = [callback]
        else:
            self.callbacks.append(callback)
        
    def _add_early_stopping_to_callbacks(self):
        monitor = f'valid_{self.monitor}'
        lower_is_better = True if 'loss' in monitor else \
            self.accepted_metrics[self.monitor]['lower_is_better']
        callback = cbs.EarlyStopping(
            monitor=monitor,
            lower_is_better=lower_is_better,
            patience=self.patience
        )
        callback = ('early_stopping', callback)
        self.callbacks.append(callback)
    
    def get_split_datasets(self, X, y, X_valid=None, y_valid=None, **fit_params):
        if X_valid is not None:
            dataset_train = self.get_dataset(X, y)
            dataset_valid = self.get_dataset(X_valid, y_valid)
            return dataset_train, dataset_valid
        return super().get_split_datasets(X, y, **fit_params)
    
    # Catch `fit_params` here and do not pass it on to the step function.
    def run_single_epoch(self, iterator, training, prefix, step_fn, **fit_params):
        if iterator is None:
            return

        batch_count = 0
        for batch in iterator:
            self.notify('on_batch_begin', batch=batch, training=training)
            step = step_fn(batch)
            self.history.record_batch(prefix + '_loss', step['loss'].item())
            if isinstance(batch, (tuple, list)):
                if isinstance(batch[0], PackedSequence):
                    batch_size = int(batch[0].batch_sizes[0])
                else:
                    batch_size = get_len(batch[0])
            else:
                batch_size = get_len(batch)
            self.history.record_batch(prefix + '_batch_size', batch_size)
            self.notify('on_batch_end', batch=batch, training=training, **step)
            batch_count += 1
        
        self.history.record(prefix + '_batch_count', batch_count)

    def on_epoch_begin(self, net, dataset_train=None, dataset_valid=None, **kwargs):
        super().on_epoch_begin(
            net, dataset_train, dataset_valid, **kwargs
        )
        if len(self.history) == 1:
            self.history.record('classes_', self.classes_.tolist())
    
    def on_train_end(self, net, X=None, y=None, **kwargs):
        super().on_train_end(net, X, y, **kwargs)

        losses = ['train_loss', 'valid_loss']
        name = self.prefix_ + 'losses'
        plot_save_stats(self.history, losses, self.results_path, name, from_batches=False)

        scores = [f'train_{self.epoch_scoring}', f'valid_{self.epoch_scoring}']
        name = self.prefix_ + self.epoch_scoring
        plot_save_stats(self.history, scores, self.results_path, name, from_batches=False)

    def collect_labels_from_dataset(self, dataset):
        y = []
        for _, yi in dataset:
            y.extend(yi) if hasattr(yi, '__iter__') \
                else y.append(yi)
        return np.array(y)

    @contextmanager
    def _current_prefix(self, prefix):
        try:
            self.prefix_ = prefix
            yield
        finally:
            self.prefix_ = ''

class UnidimensionalInnerNodes(nn.Module):
    def __init__(self, weight, input_dim, hidden_dim=0):
        super(UnidimensionalInnerNodes, self).__init__()
        self.weight = weight
        self._split_sizes = [1, hidden_dim, input_dim]
    
    def forward(self, x):
        # Split the weights.
        w = torch.t(self.weight)
        b, wh, wz = torch.split(w, self._split_sizes, dim=0)

        # Split the input.
        _, h, z = torch.split(x, self._split_sizes, dim=1)
        
        # Marginalize out the history into the bias term.
        #
        # If there is no hidden dimension, torch.mm(h, wh) returns
        # a zero tensor of shape (batch size, # inner nodes).
        bh = b + torch.mm(h, wh)  # Shape (batch size, # inner nodes)

        # Select the largest weight for each inner node.
        wmax, max_indices = torch.max(wz, dim=0)  # Shape (# inner nodes,)
        
        # Select the observations corresponding to the largest weights.
        zmax = z[:, max_indices]  # Shape (batch size, # inner nodes)

        # Compute the thresholds.
        thresholds = -(bh / wmax)

        # For each sample in the batch, compute
        # zmax > -(bh / wmax) if wmax > 0
        # zmax < -(bh / wmax) if wmax < 0
        condition = wmax > 0
        input = zmax > thresholds
        other = zmax < thresholds
        return (
            torch.where(condition, input, other).type(torch.float32),
            thresholds
        )

class LinearFromWeights(nn.Linear):
    def __init__(self, weights):
        super(LinearFromWeights, self).__init__(
            in_features=weights.shape[1],
            out_features=weights.shape[0],
            bias=False,
            device=weights.device,
            dtype=weights.dtype
        )
        with torch.no_grad():
            self.weight.copy_(weights)

class SDT(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        tree,
        prediction='max'
    ):
        super(SDT, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        
        self.tree = tree
        self.prediction = prediction

        self._validate_parameters()

        self.penalty_decay = [2 ** (-d) for d in range(tree.depth)]

        num_inner_nodes = len(tree.inner_nodes)
        num_leaf_nodes = len(tree.leaf_nodes)

        self.inner_nodes = nn.Sequential(
            nn.Linear(
                self.input_dim + 1,  # Add bias
                num_inner_nodes,
                bias=False
            ),
            nn.Sigmoid()
        )

        self.leaf_nodes = nn.Sequential(
            nn.Linear(
                num_leaf_nodes,
                self.output_dim,
                bias=False
            ),
            nn.Identity()
        )

    def forward(self, X, predict_only=False):
        path_probas, penalty, all_path_probas, thresholds = self._forward(X)

        if self.prediction == 'max':
            masked_path_probas = self._mask_path_probas(path_probas)
            logits = self.leaf_nodes(masked_path_probas)
        elif self.prediction == 'mean':
            logits = self.leaf_nodes(path_probas)

        return {
            'probas': (path_probas, all_path_probas),
            'penalties': (penalty,),
            'predictions': (logits,),
            'other': (thresholds,)
        }

    def _forward(self, X):
        device = X.device
        batch_size = X.size()[0]
        X = self._data_augment(X)

        if isinstance(self.inner_nodes, UnidimensionalInnerNodes):
            path_probas, thresholds = self.inner_nodes(X)
        else:
            path_probas = self.inner_nodes(X)
            thresholds = torch.full_like(path_probas.detach(), np.nan)
        
        path_probas = torch.unsqueeze(path_probas, dim=2)
        path_probas = torch.cat((1 - path_probas, path_probas), dim=2)

        mu = X.data.new(batch_size, 1, 1).fill_(1.0)
        penalty = torch.tensor(0.0).to(device)

        all_path_probas = [mu.view(batch_size, -1)]
        
        full_node_indices_per_layer = get_node_indices_per_layer(self.tree.depth)
        
        # Propagate through the tree to compute the final path probabilities
        # and the regularization term.
        for i_layer in range(self.tree.depth):
            full_node_indices = full_node_indices_per_layer[i_layer]

            # Get each node's index in the current layer.
            layer_aligned_node_indices = \
                self.tree.layer_aligned_inner_node_indices_per_layer[i_layer]

            # Get each node's index in the entire tree.
            tree_aligned_node_indices = \
                self.tree.tree_aligned_inner_node_indices_per_layer[i_layer]
            
            num_nodes_in_full_layer = len(full_node_indices)
            num_nodes_in_layer = len(layer_aligned_node_indices)
    
            if num_nodes_in_full_layer > num_nodes_in_layer:
                _path_probas = torch.full(
                    (batch_size, num_nodes_in_full_layer, 2),
                    1.0,
                    dtype=_path_probas.dtype,
                    device=_path_probas.device,
                )
                _path_probas[:, layer_aligned_node_indices, :] = \
                    path_probas[:, tree_aligned_node_indices, :]
            else:
                _path_probas = path_probas[:, full_node_indices, :]

            # Extract internal nodes in the current layer to compute the
            # regularization term.
            penalty += self._cal_penalty(i_layer, mu, _path_probas)
 
            # `mu` grows from the initial shape (B, 1, 1) to (B, 1, 2) to (B, 2, 2)
            # to (B, 4, 2) to (B, 8, 2), etc.
            #
            # For example, when `layer_idx = 1`, the line below does the following transformation:
            # mu = [[[a, b]], [[a, b]]]  (shape (B, 1, 2))
            # mu.view(batch_size, -1, 1) = [[[a], [b]], [[a], [b]]]  (shape (B, 2, 1))
            # mu.view(batch_size, -1, 1).repeat(1, 1, 2) = [[[a, a], [b, b]], [[a, a], [b, b]]]  (shape (B, 2, 2))
            mu = mu.view(batch_size, -1, 1).repeat(1, 1, 2)

            mu = mu * _path_probas

            _all_path_probas = mu.detach().clone()
            mask = torch.zeros(num_nodes_in_full_layer, dtype=torch.bool, device=mu.device)
            mask[layer_aligned_node_indices] = True
            _all_path_probas[:, ~mask, :] = np.nan
            _all_path_probas = _all_path_probas.view(batch_size, -1)
            all_path_probas += [_all_path_probas]
    
        mu = mu.view(batch_size, -1)
        
        if mu.shape[1] > len(self.tree.leaf_nodes):
            mu = mu[:, self.tree.bottom_layer_aligned_leaf_node_indices]
        
        all_path_probas = torch.cat(all_path_probas, dim=1)

        return mu, penalty, all_path_probas, thresholds
        
    def _cal_penalty(self, i_layer, _mu, _path_prob):
        num_nodes_in_layer = 2 ** i_layer
        num_nodes_in_next_layer = 2 ** (i_layer + 1)

        penalty = torch.tensor(0.0).to(_mu.device)

        batch_size = _mu.shape[0]
        _mu = _mu.view(batch_size, num_nodes_in_layer)
        _path_prob = _path_prob.view(batch_size, num_nodes_in_next_layer)

        for i in range(num_nodes_in_layer):
            node_index = 2 ** i_layer - 1 + i
            if not node_index in self.tree.inner_nodes:
                continue
            
            # Find the tree index of the right child.
            right_child_index = 2 * node_index + 2

            # Convert the tree index to an index in 
            # [0, `num_nodes_in_next_layer`).
            i_rc = right_child_index - num_nodes_in_next_layer + 1

            alpha = torch.sum(_path_prob[:, i_rc] * _mu[:, i], dim=0)
            alpha /= torch.sum(_mu[:, i], dim=0)
            _penalty = (torch.log(alpha) + torch.log(1 - alpha))

            if _penalty.isnan() or _penalty.isinf():
                # @TODO: Handle this case.
                continue

            penalty -= 0.5 * self.penalty_decay[i_layer] * _penalty

        return penalty
    
    def _data_augment(self, X):
        batch_size = X.size()[0]
        X = X.view(batch_size, -1)
        bias = torch.ones(batch_size, 1).to(X.device)
        X = torch.cat((bias, X), 1)
        return X

    def _validate_parameters(self):
        if not self.prediction in ['mean', 'max']:
            raise ValueError(
                f"Invalid value '{self.prediction}' for parameter `prediction`. "
                "Valid options are: 'mean', 'max'."
            )
    
    def _mask_path_probas(self, path_probas):
        path_probas_np = path_probas.detach().cpu().numpy()
        assert np.allclose(path_probas_np.sum(axis=1), 1.0)
        max_indices = path_probas.argmax(dim=1).unsqueeze(1)
        mask = torch.zeros_like(path_probas)
        mask.scatter_(1, max_indices, 1.0)
        return mask

    def _align_axes(self):
        if not isinstance(self.inner_nodes, UnidimensionalInnerNodes):
            self.inner_nodes = UnidimensionalInnerNodes(
                self.inner_nodes[0].weight, self.input_dim,
            )
    
    def _update_weights_after_pruning(
        self,
        removed_inner_node_indices,
        removed_leaf_node_indices
    ):
        for name, module in self.named_modules():
            if name in ALL_NODE_MODULES:
                if isinstance(module, nn.Sequential):
                    weight = module[0].weight.detach()
                else:
                    weight = module.weight.detach()
                
                if name == 'inner_nodes':
                    mask = np.ones(weight.shape[0], dtype=bool)
                    mask[removed_inner_node_indices] = False
                    new_weight = weight[mask]
                else:
                    assert 'leaf_nodes' in name
                    mask = np.ones(weight.shape[1], dtype=bool)
                    mask[removed_leaf_node_indices] = False
                    new_weight = weight[:, mask]
                
                if isinstance(module, UnidimensionalInnerNodes):
                    module.weight = nn.Parameter(new_weight)
                else:
                    assert isinstance(module, nn.Sequential)
                    module[0] = LinearFromWeights(new_weight)
    
    def _perform_node_pruning(self, eliminate_node):
        node_indices_to_remove = np.flatnonzero(eliminate_node)

        # @TODO: Handle this case although it should not happen in practice.
        for node in self.tree.inner_nodes.values():
            if node.index in node_indices_to_remove:
                continue
            num_removed_children = 0
            for child in node.children:
                if child.index in node_indices_to_remove:
                    num_removed_children += 1
            if num_removed_children == 2:
                raise ValueError(
                    f"Inner node {node.index} is childless after pruning!"
                )

        tree_aligned_removed_inner_node_indices = []
        tree_aligned_removed_leaf_node_indices = []
        for index in node_indices_to_remove:
            node = self.tree.nodes[index]
            if node.is_leaf:
                tree_aligned_removed_leaf_node_indices.append(
                    self.tree.leaf_node_index(node)
                )
            else:
                tree_aligned_removed_inner_node_indices.append(
                    self.tree.inner_node_index(node)
                )

        sorted_nodes = list(self.tree.sorted_nodes.values())
        for node in sorted_nodes[::-1]:  # From leaves to root
            if node.index in node_indices_to_remove:
                self.tree.remove_leaf_node(node.index)
        
        # Remove single child nodes.
        tree_aligned_removed_inner_node_indices.extend(
            self.tree.remove_single_child_nodes()
        )

        # Update weights.
        self._update_weights_after_pruning(
            tree_aligned_removed_inner_node_indices,
            tree_aligned_removed_leaf_node_indices
        )
        
    def _draw_tree(self, features, classes, thresholds=None, edge_attrs=None):
        assert isinstance(self.inner_nodes, UnidimensionalInnerNodes)
    
        leaf_node_weights = self.leaf_nodes[0].weight.detach().cpu().numpy()
        leaf_node_probas = softmax(leaf_node_weights, axis=0)
        leaf_node_preds = np.argmax(leaf_node_weights, axis=0).astype(int)
        
        w = torch.t(self.inner_nodes.weight).detach().cpu()
        _, _, wz = torch.split(w, self.inner_nodes._split_sizes, dim=0)
        wmax, max_indices = torch.max(wz, dim=0)

        if thresholds is not None:
            go_right = ((thresholds < 0) & (wmax > 0)) | ((thresholds > 1) & (wmax < 0))
            go_left = ((thresholds < 0) & (wmax < 0)) | ((thresholds > 1) & (wmax > 0))

        inner_node_labels = {}
        leaf_node_labels = {}
        for node in self.tree.nodes.values():
            if node.is_leaf:
                index = self.tree.leaf_node_index(node)
                pred_class = leaf_node_preds[index]
                class_proba = leaf_node_probas[pred_class, index]
                label = f'{classes[pred_class]} ({class_proba:.2f})'
                leaf_node_labels[node.index] = label
            else:
                index = self.tree.inner_node_index(node)
                max_feature = max_indices[index]
                if (thresholds is not None) and go_right[:, index].all():
                    label = "Go right"
                elif (thresholds is not None) and go_left[:, index].all():
                    label = "Go left"
                else:
                    label = features[max_feature]
                inner_node_labels[node.index] = label
            
        return draw_tree(self.tree, inner_node_labels, leaf_node_labels, edge_attrs)



class SoftDecisionTreeClassifier(NeuralNetClassifier):
    def __init__(
        self,
        *,
        initial_depth=2,
        max_depth=5,
        grow_incrementally=True,
        lambda_=0.001,
        **kwargs
    ):
        super().__init__(**kwargs)

        if self.warm_start:
            warnings.warn(
                "Setting `warm_start` to `True` has no effect "
                "since `fit` is overriden."
            )
        
        if grow_incrementally:
            assert self.monitor is not None

        self.initial_depth = initial_depth
        self.max_depth = max_depth
        self.grow_incrementally = grow_incrementally
        self.lambda_ = lambda_
    
    def get_loss(self, y_pred, y_true, X=None, training=False):
        logits = y_pred['predictions'][0]
        y_true = to_tensor(y_true, device=self.device)
        loss = self.criterion_(logits, y_true)
        penalty = y_pred['penalties'][0]
        loss += self.lambda_ * penalty
        return loss

    def initialize_module(self):
        kwargs = self.get_params_for('module')
        if getattr(self, 'tree_', False):
            kwargs['tree'] = self.tree_
        else:
            # Use a decision stump as a default tree
            # to avoid errors when initializing the optimizer.
            kwargs['tree'] = create_decision_stump()
        # print(kwargs)
        # kwargs.pop('tree')
        module = self.initialized_instance(self.module, kwargs)
        self.module_ = module
        return self
    
    def _set_weights(self, previous_tree, previous_params, nodes_to_optimize=[]):
        def hook(grad, mask):
            return grad * mask
    
        for name, param in self.get_all_learnable_params():
            previous_param = previous_params[name]

            new_param = []
            grad_mask = torch.zeros_like(param)

            if name.startswith('inner_nodes'):
                for node in self.tree_.sorted_inner_nodes.values():
                    if node in nodes_to_optimize:
                        index = self.tree_.inner_node_index(node)
                        grad_mask[index, :] = 1.0
                    if node.index in previous_tree.inner_nodes:
                        index = previous_tree.inner_node_index(node)
                        _new_param = previous_param[index]
                    else:
                        index = previous_tree.inner_node_index(node.parent)
                        std = math.sqrt(1 / (node.layer_index+1))
                        _new_param = previous_param[index].detach().clone()
                        noise = torch.normal(0.0, std, size=_new_param.size())
                        _new_param += noise.to(_new_param.device)
                    new_param.append(_new_param)
                new_param = torch.stack(new_param, dim=0)
            else:
                assert 'leaf_nodes' in name
                for node in self.tree_.sorted_leaf_nodes.values():
                    if node in nodes_to_optimize:
                        index = self.tree_.leaf_node_index(node)
                        grad_mask[:, index] = 1.0
                    if node.index in previous_tree.leaf_nodes:
                        index = previous_tree.leaf_node_index(node)
                        _new_param = previous_param[:, index]
                    elif hasattr(node, 'params_'):
                        _new_param = node.params_[name]
                        delattr(node, 'params_')
                    else:
                        index = self.tree_.leaf_node_index(node)
                        _new_param = param[:, index]
                    new_param.append(_new_param)
                new_param = torch.stack(new_param, dim=1)

            with torch.no_grad():
                param.copy_(new_param)
            
            if nodes_to_optimize and param.requires_grad:
                param.register_hook(partial(hook, mask=grad_mask))
    
    def _print_weights(self, s):
        print(f"Inner node weights after {s}:", self.module_.inner_nodes[0].weight)
        print(f"Leaf node weights after {s}:", self.module_.leaf_nodes[0].weight)
        print("Inner node indices:", self.tree_.inner_nodes.keys())
        print("Leaf node indices:", self.tree_.leaf_nodes.keys())
        print('\n\n\n')
    
    def fit(self, X, y, **fit_params):
        if not self.grow_incrementally:
            self.tree_ = create_decision_tree(self.max_depth)
            return super().fit(X, y, **fit_params)

        self.tree_ = create_decision_tree(depth=self.initial_depth) # initial depth = 2

        # Perform initial optimization.
        self.set_params(callbacks__checkpoint__fn_prefix=f'initial_best_')
        
        self.initialize()
        """
        check_training_readiness()
        initialize_callbacks
        initialize_module -> rewrite
        initialize_criterion
        initialize_optimizer
        initialize_history
        validate_params
        """
        with self._current_prefix('initial_'):
            self.partial_fit(X, y, **fit_params)

        if self.verbose:
            self._print_weights("initial optimization")

        previous_tree = copy.deepcopy(self.tree_)
        previous_params = dict(self.get_all_learnable_params())

        checkpoint = dict(self.callbacks_).get('checkpoint')
        assert checkpoint.load_best
        scoring = checkpoint.monitor.replace('_best', '')
        lower_is_better = True if 'loss' in self.monitor else \
            self.accepted_metrics[self.monitor]['lower_is_better']
        best_valid_score = self.history[-1][scoring]

        iteration = 1

        while len(self.tree_.suboptimal_leaves) > 0:
            self.set_params(
                callbacks__checkpoint__fn_prefix=f'{iteration:02d}_best_'
            )

            suboptimal_leaf = self.tree_.suboptimal_leaves.pop()
            if suboptimal_leaf.layer_index == self.max_depth:
                break

            # Store the parameters of the suboptimal leaf in case
            # we will retain it as optimal.
            params = {}
            index = previous_tree.leaf_node_index(suboptimal_leaf)
            for name, param in previous_params.items():
                if 'leaf_nodes' in name:
                    params[name] = param[:, index].detach().clone()
            suboptimal_leaf.params_ = params

            # Split suboptimal leaf into inner node with two leaves.
            self.tree_.split_node(index=suboptimal_leaf.index)

            nodes_to_optimize = [suboptimal_leaf]
            nodes_to_optimize += suboptimal_leaf.children

            self.initialize()
            self._set_weights(
                previous_tree, previous_params, nodes_to_optimize=nodes_to_optimize
            )
            with self._current_prefix(f'{iteration:02d}_'):
                self.partial_fit(X, y, **fit_params)

            if self.verbose:
                self._print_weights(f"iteration {iteration}")
            
            previous_tree = copy.deepcopy(self.tree_)
            previous_params = dict(self.get_all_learnable_params())

            valid_score = self.history[-1][scoring]
            improved = valid_score < best_valid_score if lower_is_better else \
                valid_score > best_valid_score
            if improved:
                best_valid_score = valid_score
            else:
                self.tree_.unsplit_node(index=suboptimal_leaf.index)

            iteration += 1
        
        # Perform global optimization.
        self.set_params(callbacks__checkpoint__fn_prefix=f'final_best_')

        self.initialize()
        self._set_weights(previous_tree, previous_params)
        with self._current_prefix('final_'):
            self.partial_fit(X, y, **fit_params)
        
        if self.verbose:
            self._print_weights("global optimization")

        return self

    def evaluation_step(self, batch, training=False):
        self.check_is_fitted()
        Xi, _ = unpack_data(batch)
        with torch.set_grad_enabled(training):
            self._set_training(training)
            y_pred = self.infer(Xi, predict_only=True)
            return (
                y_pred['predictions'][0],  # logits
                y_pred['probas'][1],  # all path probabilities
                *y_pred['other']  # thresholds
            )
    
    def align_axes(self):
        self.module_._align_axes()
    
    def prune_tree(self, all_path_probas, pruning_threshold=0.05):
        average_path_probas = all_path_probas.mean(dim=0)
        eliminate_node = (average_path_probas < pruning_threshold).tolist()
        self.module_._perform_node_pruning(eliminate_node)
    
    def draw_tree(
        self,
        features,
        labels,
        all_path_probas=None,
        thresholds=None,
        X=None,
        index=None,
        max_width=5
    ):
        if all_path_probas is None:
            if X is None:
                raise ValueError(
                    "Input argument `X` must not be `None` when "
                    "`all_path_probas=None`."
                )
            # Avoid shuffling the data by setting `training=False`.
            _, all_path_probas, thresholds = self.forward(X, training=False)
        
        tree_depth = self.module_.tree.depth
        node_indices_per_layer = get_node_indices_per_layer(tree_depth+1)

        edge_attrs = {}
        for i_layer, node_indices in node_indices_per_layer.items():
            if i_layer == 0:
                continue
            path_probas = all_path_probas[:, node_indices]
            mean_path_probas = path_probas[index].mean(axis=0)
            for i, p in zip(node_indices, mean_path_probas):
                if not p.isnan():
                    p = p.item()
                    width = str(np.interp(p, [0, 1], [1, max_width]))
                    style = '' if p > 0 else 'dashed'
                    label = f'{100 * p:.1f}%'
                    edge_attr = {
                        'penwidth': width,
                        'style': style,
                        'label': label
                    }
                    edge_attrs[i] = edge_attr
        
        if thresholds is not None:
            thresholds = thresholds[index]
        
        return self.module_._draw_tree(features, labels, thresholds, edge_attrs=edge_attrs)
    
    def save_tree(self, features, labels, suffix=''):
        graph = self.module_._draw_tree(features, labels)
        graph.render('tree%s' % suffix, self.results_path, view=False, format='png')

class SDTClassifer(SoftDecisionTreeClassifier):
    def __init__(self, **kwargs):
        super().__init__(module=SDT, **kwargs)
        
        