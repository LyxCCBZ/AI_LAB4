from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


@dataclass
class ModelOutput:
    logits: torch.Tensor
    attention: Optional[torch.Tensor] = None


class GRUSeq2Seq(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        pad_id: int,
        bos_id: int,
        eos_id: int,
        unk_id: int,
        attention: bool,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.attention = attention
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.encoder = nn.GRU(
            embedding_dim,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.bridge = nn.Linear(hidden_size, hidden_size)
        self.decoder = nn.GRU(
            embedding_dim + hidden_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        if attention:
            self.attention_projection = nn.Linear(hidden_size * 2, hidden_size)
            self.attention_score = nn.Linear(hidden_size, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size * 2 + embedding_dim, vocab_size)

    def encode(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = source.ne(self.pad_id).sum(dim=1).clamp_min(1).cpu()
        embedded = self.dropout(self.embedding(source))
        packed = pack_padded_sequence(
            embedded, lengths, batch_first=True, enforce_sorted=False
        )
        packed_outputs, final_hidden = self.encoder(packed)
        outputs, _ = pad_packed_sequence(
            packed_outputs, batch_first=True, total_length=source.size(1)
        )
        hidden = torch.tanh(self.bridge(final_hidden))
        return outputs, hidden

    def _attend(
        self, decoder_hidden: torch.Tensor, encoder_outputs: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query = decoder_hidden[-1]
        expanded = query.unsqueeze(1).expand(-1, encoder_outputs.size(1), -1)
        energy = torch.tanh(
            self.attention_projection(torch.cat([expanded, encoder_outputs], dim=-1))
        )
        scores = self.attention_score(energy).squeeze(-1)
        scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights

    def forward(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        teacher_forcing_ratio: float = 1.0,
    ) -> ModelOutput:
        encoder_outputs, hidden = self.encode(source)
        source_mask = source.eq(self.pad_id)
        batch_size = source.size(0)
        input_token = target[:, 0]
        logits: list[torch.Tensor] = []
        attention_weights: list[torch.Tensor] = []
        context = encoder_outputs.new_zeros(batch_size, self.hidden_size)

        for step in range(1, target.size(1)):
            embedded = self.dropout(self.embedding(input_token))
            decoder_input = torch.cat([embedded, context], dim=-1).unsqueeze(1)
            decoder_output, hidden = self.decoder(decoder_input, hidden)
            step_hidden = decoder_output[:, 0]
            if self.attention:
                context, weights = self._attend(hidden, encoder_outputs, source_mask)
                attention_weights.append(weights)
            else:
                context = hidden[-1]
            prediction = self.output(
                torch.cat([step_hidden, context, embedded], dim=-1)
            )
            logits.append(prediction)
            use_teacher = torch.rand(batch_size, device=source.device).lt(teacher_forcing_ratio)
            sampled = prediction.argmax(dim=-1)
            input_token = torch.where(use_teacher, target[:, step], sampled)

        stacked = torch.stack(logits, dim=1)
        attention = (
            torch.stack(attention_weights, dim=1) if attention_weights else None
        )
        return ModelOutput(stacked, attention)

    @torch.no_grad()
    def greedy_decode(
        self, source: torch.Tensor, max_length: int
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        self.eval()
        encoder_outputs, hidden = self.encode(source)
        source_mask = source.eq(self.pad_id)
        batch_size = source.size(0)
        input_token = source.new_full((batch_size,), self.bos_id)
        context = encoder_outputs.new_zeros(batch_size, self.hidden_size)
        generated = [input_token]
        attention_weights: list[torch.Tensor] = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=source.device)
        for _ in range(max_length - 1):
            embedded = self.embedding(input_token)
            decoder_input = torch.cat([embedded, context], dim=-1).unsqueeze(1)
            decoder_output, hidden = self.decoder(decoder_input, hidden)
            step_hidden = decoder_output[:, 0]
            if self.attention:
                context, weights = self._attend(hidden, encoder_outputs, source_mask)
                attention_weights.append(weights)
            else:
                context = hidden[-1]
            logits = self.output(torch.cat([step_hidden, context, embedded], dim=-1))
            input_token = logits.argmax(dim=-1)
            input_token = torch.where(
                finished, torch.full_like(input_token, self.pad_id), input_token
            )
            generated.append(input_token)
            finished |= input_token.eq(self.eos_id)
            if finished.all():
                break
        tokens = torch.stack(generated, dim=1)
        attention = torch.stack(attention_weights, dim=1) if attention_weights else None
        return tokens, attention


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_position: int, dropout: float):
        super().__init__()
        position = torch.arange(max_position).unsqueeze(1)
        scale = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        encoding = torch.zeros(max_position, d_model)
        encoding[:, 0::2] = torch.sin(position * scale)
        encoding[:, 1::2] = torch.cos(position * scale)
        self.register_buffer("encoding", encoding.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, embedded: torch.Tensor) -> torch.Tensor:
        return self.dropout(embedded + self.encoding[:, : embedded.size(1)].to(embedded.dtype))


class TransformerSeq2Seq(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        nhead: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        dim_feedforward: int,
        dropout: float,
        max_position: int,
        pad_id: int,
        bos_id: int,
        eos_id: int,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position = PositionalEncoding(d_model, max_position, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_encoder_layers, enable_nested_tensor=False)
        decoder_norm = nn.LayerNorm(d_model)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers, norm=decoder_norm)
        self.output = nn.Linear(d_model, vocab_size)
        self.output.weight = self.embedding.weight
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def _embed(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.position(self.embedding(tokens) * math.sqrt(self.d_model))

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> ModelOutput:
        source_padding = source.eq(self.pad_id)
        target_padding = target.eq(self.pad_id)
        memory = self.encoder(self._embed(source), src_key_padding_mask=source_padding)
        decoder_input = target[:, :-1]
        causal_mask = torch.triu(
            torch.ones(
                decoder_input.size(1),
                decoder_input.size(1),
                dtype=torch.bool,
                device=source.device,
            ),
            diagonal=1,
        )
        decoded = self.decoder(
            self._embed(decoder_input),
            memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=target_padding[:, :-1],
            memory_key_padding_mask=source_padding,
        )
        return ModelOutput(self.output(decoded))

    @torch.no_grad()
    def greedy_decode(
        self, source: torch.Tensor, max_length: int
    ) -> tuple[torch.Tensor, None]:
        self.eval()
        source_padding = source.eq(self.pad_id)
        memory = self.encoder(self._embed(source), src_key_padding_mask=source_padding)
        generated = source.new_full((source.size(0), 1), self.bos_id)
        finished = torch.zeros(source.size(0), dtype=torch.bool, device=source.device)
        for _ in range(max_length - 1):
            causal_mask = torch.triu(
                torch.ones(
                    generated.size(1),
                    generated.size(1),
                    dtype=torch.bool,
                    device=source.device,
                ),
                diagonal=1,
            )
            decoded = self.decoder(
                self._embed(generated),
                memory,
                tgt_mask=causal_mask,
                memory_key_padding_mask=source_padding,
            )
            token = self.output(decoded[:, -1]).argmax(dim=-1)
            token = torch.where(finished, torch.full_like(token, self.pad_id), token)
            generated = torch.cat([generated, token.unsqueeze(1)], dim=1)
            finished |= token.eq(self.eos_id)
            if finished.all():
                break
        return generated, None


def build_model(config: dict[str, object], vocab_size: int) -> nn.Module:
    parameters = dict(config["model_config"])
    parameters["vocab_size"] = vocab_size
    if config["model"] == "gru":
        return GRUSeq2Seq(**parameters, attention=bool(config["attention"]))
    if config["model"] == "transformer":
        return TransformerSeq2Seq(**parameters)
    raise ValueError(f"Unknown model type: {config['model']}")
