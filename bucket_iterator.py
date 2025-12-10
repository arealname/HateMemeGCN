# -*- coding: utf-8 -*-
import math
import random
import torch
import numpy as np

class BucketIterator(object):
    def __init__(self, data, batch_size, sort_key='context_indices', shuffle=True, sort=False, opt=None):
        self.shuffle = shuffle
        self.sort = sort
        self.sort_key = sort_key
        self.opt = opt
        self.batches = self.sort_and_pad(data, batch_size)
        self.batch_len = len(self.batches)

    def sort_and_pad(self, data, batch_size):
        num_batch = int(math.ceil(len(data) / batch_size))
        if self.sort:
            sorted_data = sorted(data, key=lambda x: len(x[self.sort_key]))
        else:
            sorted_data = data
        batches = []
        for i in range(num_batch):
            batch = self.pad_data(sorted_data[i*batch_size : (i+1)*batch_size])
            batches.append(batch)
        return batches

    def pad_data(self, batch_data):
        batch_label = []
        batch_graph = []
        batch_box_vit = []
        batch_bert_indices = []
        batch_box_indices = []

        # --------------------------
        # 计算 batch 内统一的最大尺寸
        # --------------------------
        bert_indices_max_len = max([len(t['bert_indices']) for t in batch_data])
        box_max_len = max([len(t['box_vit']) for t in batch_data])
        box_indices_max_len = max([sum([len(x_) for x_ in t['box_indices']]) for t in batch_data])

        # 最大图大小 = bert_len + box_max_len
        graph_size = bert_indices_max_len + box_max_len

        for item in batch_data:
            label = item['label']
            graph = item['graph']
            box_vit = item['box_vit']
            box_indices = item['box_indices']
            bert_indices = item['bert_indices']
            image_graph = item['image_graph']

            # ---------------------
            # pad graph
            # ---------------------
            pad_rows = graph_size - graph.shape[0]
            pad_cols = graph_size - graph.shape[1]
            graph = np.pad(graph, ((0, pad_rows), (0, pad_cols)), 'constant')

            # 融合 image_graph
            for i in range(image_graph.shape[0]-1):
                for j in range(image_graph.shape[1]):
                    val = image_graph[i][j] if not np.isnan(image_graph[i][j]) else 0
                    row_idx = j + bert_indices_max_len
                    col_idx = i + 1
                    if row_idx < graph_size and col_idx < graph_size:
                        graph[row_idx, col_idx] = val + 1
                        graph[col_idx, row_idx] = val + 1

            for i in range(image_graph.shape[1]):
                idx = i + bert_indices_max_len
                if idx < graph_size:
                    graph[idx, idx] = 1

            # ---------------------
            # pad box_indices
            # ---------------------
            new_box_indices = []
            for box_indice in box_indices:
                box_indice = list(box_indice)
                if len(box_indice) < box_indices_max_len:
                    box_indice += [0] * (box_indices_max_len - len(box_indice))
                new_box_indices.append(np.array(box_indice))
            while len(new_box_indices) < box_max_len:
                new_box_indices.append(np.zeros(box_indices_max_len, dtype=int))
            new_box_indices = np.array(new_box_indices)

            # ---------------------
            # pad bert_indices
            # ---------------------
            padded_bert_indices = np.pad(bert_indices, (0, bert_indices_max_len - len(bert_indices)), 'constant')

            # ---------------------
            # pad box_vit
            # ---------------------
            t = []
            for x in box_vit:
                if isinstance(x, torch.Tensor):
                    x = x.detach().cpu().numpy()
                else:
                    x = np.array(x)
                if x.ndim == 0:
                    x = np.array([x])
                elif x.ndim > 1:
                    x = x.flatten()
                if x.shape[0] < 768:
                    x = np.pad(x, (0, 768 - x.shape[0]), 'constant')
                elif x.shape[0] > 768:
                    x = x[:768]
                t.append(x)
            while len(t) < box_max_len:
                t.append(np.zeros(768, dtype=np.float32))
            t_array = np.stack(t)  # shape (box_max_len, 768)

            # ---------------------
            # 保存 batch
            # ---------------------
            batch_label.append(label)
            batch_graph.append(graph)
            batch_box_vit.append(t_array)
            batch_bert_indices.append(padded_bert_indices)
            batch_box_indices.append(new_box_indices)

        # ---------------------
        # 转成 tensor
        # ---------------------
        batch_graph = torch.tensor(np.stack(batch_graph), dtype=torch.float)
        batch_box_vit = torch.tensor(np.stack(batch_box_vit), dtype=torch.float)
        batch_bert_indices = torch.tensor(np.stack(batch_bert_indices), dtype=torch.long)
        batch_box_indices = torch.tensor(np.stack(batch_box_indices), dtype=torch.long)
        batch_label = torch.tensor(batch_label, dtype=torch.long)

        return {
            'label': batch_label,
            'graph': batch_graph,
            'box_vit': batch_box_vit,
            'bert_indices': batch_bert_indices,
            'box_indices': batch_box_indices
        }

    def __iter__(self):
        if self.shuffle:
            random.shuffle(self.batches)
        for batch in self.batches:
            yield batch
