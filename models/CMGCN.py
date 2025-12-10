# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.dynamic_rnn import DynamicLSTM

class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        nn.init.xavier_uniform_(self.weight)
        if bias:
            nn.init.zeros_(self.bias)

    def forward(self, text, adj):
        # text: (batch_size, seq_len, in_features)
        # adj: (batch_size, seq_len, seq_len)
        hidden = torch.matmul(text, self.weight)  # (batch_size, seq_len, out_features)
        denom = torch.sum(adj, dim=2, keepdim=True) + 1
        output = torch.matmul(adj, hidden.float()) / denom
        if self.bias is not None:
            return output + self.bias
        else:
            return output

class CMGCN(nn.Module):
    def __init__(self, bert, opt):
        super(CMGCN, self).__init__()
        self.opt = opt
        self.bert = bert
        
        self.gc1 = GraphConvolution(2*opt.hidden_dim, 2*opt.hidden_dim)
        self.gc2 = GraphConvolution(2*opt.hidden_dim, 2*opt.hidden_dim)
        
        self.text_lstm = DynamicLSTM(opt.bert_dim, opt.hidden_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.vit_fc = nn.Linear(768, 2*opt.hidden_dim)
        self.fc = nn.Linear(2*opt.hidden_dim, opt.polarities_dim)

    def forward(self, inputs):
        bert_indices, graph, box_vit = inputs
        bert_text_len = torch.sum(bert_indices != 0, dim=-1).cpu()  # DynamicLSTM 要求 lengths 在 CPU 上

        # 新版 transformers，去掉 output_all_encoded_layers
        encoder_layer = self.bert(input_ids=bert_indices, attention_mask=(bert_indices != 0))[0]

        # LSTM
        text_out, (_, _) = self.text_lstm(encoder_layer, bert_text_len)

        # Vit fc
        box_vit = self.vit_fc(box_vit)

        # 拼接
        features = torch.cat([text_out, box_vit], dim=1)  # [batch, seq_len+box_len, hidden]

        # GCN
        x = F.relu(self.gc1(features, graph))
        x = F.relu(self.gc2(x, graph))

        # 注意力池化
        alpha_mat = torch.matmul(features, x.transpose(1, 2))
        alpha = F.softmax(alpha_mat.sum(1, keepdim=True), dim=2)
        x = torch.matmul(alpha, x).squeeze(1)

        output = self.fc(x)
        return output
