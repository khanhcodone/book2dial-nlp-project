"""M3: BiLSTM encoder-decoder with attention and copying, trained from scratch.

The model is the pointer-generator network of See et al. (2017, "Get To The Point"), without its
coverage loss. An LSTM decoder with additive attention writes the answer. At each step a gate mixes two
distributions: a word from the vocabulary, or a word copied from the input. ``--no-copy`` removes the
copy part, to measure what it adds.

    python -m src.baselines.bilstm --train data/splits/train.jsonl --input data/splits/dev.jsonl \
        --output results/m3_seed42_dev_predictions.jsonl --checkpoint checkpoints/m3_seed42.pt --seed 42

The trained model is saved in ``--checkpoint``. When that file exists it is loaded and nothing is
trained, so the test run uses exactly the model that was chosen on dev (``--train`` is then not needed).

Input: the section title and the question, the previous answer, and the start of the textbook
subsection. The subword vocabulary (BPE) is learned on the train split. Training stops when the loss on
10% of the train dialogues no longer improves, so dev is only used to choose the settings.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from src.baselines._template import read_rows
from src.normalize import normalize

PAD, BOS, EOS, SEP = range(4)
VOCABULARY = 8000
MAX_QUESTION, MAX_PREVIOUS, MAX_ANSWER = 60, 100, 180  # subwords; 94% of the train answers fit
VALIDATION_SHARE = 0.1
PATIENCE = 4  # epochs without a better validation loss before training stops


# ---------------------------------------------------------------- data
def input_parts(row):
    """The three texts that the model reads."""
    previous = row["history"][-1]["answer"] if row["history"] else ""
    return f"{row['title'].replace('-', ' ')} {row['question']}", previous, row["context"]


def train_tokenizer(rows):
    """Byte-level BPE, so every text can be written and turned back without unknown words."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCABULARY, special_tokens=["<pad>", "<bos>", "<eos>", "<sep>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    contexts = sorted({row["context"] for row in rows})  # the turns of a dialogue share one context
    tokenizer.train_from_iterator(contexts + [text for row in rows for text in (row["question"], row["reference"])],
                                  trainer)
    return tokenizer


def encode_source(tokenizer, row, max_context):
    """Return the input as token ids, and the part (0, 1 or 2) that each token belongs to."""
    question, previous, context = (tokenizer.encode(text).ids for text in input_parts(row))
    ids, parts = [], []
    for part, tokens in enumerate((question[:MAX_QUESTION], previous[:MAX_PREVIOUS], context[:max_context])):
        tokens = tokens if part == 2 else tokens + [SEP]
        ids += tokens
        parts += [part] * len(tokens)
    return torch.tensor(ids), torch.tensor(parts)


def make_batches(samples, size, rng=None):
    """Group samples of similar answer length. With ``rng`` the batches differ in every epoch."""
    order = list(range(len(samples)))
    if rng:
        rng.shuffle(order)
    chunk = size * 40 if rng else len(order)
    batches = []
    for start in range(0, len(order), chunk):
        part = sorted(order[start:start + chunk], key=lambda number: len(samples[number][2]))
        batches += [part[i:i + size] for i in range(0, len(part), size)]
    if rng:
        rng.shuffle(batches)
    return [[pad_sequence([samples[number][field] for number in batch], batch_first=True, padding_value=PAD)
             for field in range(3)] for batch in batches]


# ---------------------------------------------------------------- model
class PointerGenerator(nn.Module):
    def __init__(self, vocabulary, size=256, attention=128, dropout=0.3, copy=True):
        super().__init__()
        self.embed = nn.Embedding(vocabulary, size, padding_idx=PAD)
        self.part = nn.Embedding(3, size)
        self.encoder = nn.LSTM(size, size, batch_first=True, bidirectional=True)
        self.start = nn.Linear(2 * size, 4 * size)
        self.decoder = nn.LSTMCell(3 * size, 2 * size)
        self.key = nn.Linear(2 * size, attention, bias=False)
        self.query = nn.Linear(2 * size, attention)
        self.energy = nn.Linear(attention, 1, bias=False)
        self.readout = nn.Linear(4 * size, size)
        self.bias = nn.Parameter(torch.zeros(vocabulary))
        self.gate = nn.Linear(5 * size, 1) if copy else None
        self.dropout = nn.Dropout(dropout)
        for table in (self.embed, self.part):  # with 0.02 the model without copying hardly learned anything
            nn.init.normal_(table.weight, std=0.1)

    def encode(self, source, parts):
        mask = source != PAD
        embedded = self.dropout(self.embed(source) + self.part(parts))
        packed = pack_padded_sequence(embedded, mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        states, (last, _) = self.encoder(packed)
        states = pad_packed_sequence(states, batch_first=True, total_length=source.size(1))[0]
        state = torch.tanh(self.start(torch.cat([last[0], last[1]], 1))).chunk(2, 1)
        return (states, self.key(states), mask), state, states.new_zeros(states.size(0), states.size(2))

    def step(self, word, state, context, memory):
        """Read one word. Returns the new state and context, the attention, and the features for the output."""
        states, keys, mask = memory
        embedded = self.dropout(self.embed(word))
        state = self.decoder(torch.cat([embedded, context], 1), state)
        scores = self.energy(torch.tanh(keys + self.query(state[0]).unsqueeze(1))).squeeze(2)
        attention = scores.masked_fill(~mask, -math.inf).softmax(1)
        context = torch.bmm(attention.unsqueeze(1), states).squeeze(1)
        return state, context, attention, torch.cat([state[0], context, embedded], 1)

    def vocabulary_scores(self, features):
        hidden = self.dropout(torch.tanh(self.readout(features[..., :-self.embed.embedding_dim])))
        return F.linear(hidden, self.embed.weight, self.bias)  # input and output embeddings are shared

    def loss(self, source, parts, target):
        """Sum of the negative log probabilities of the target words, and their number."""
        memory, state, context = self.encode(source, parts)
        attentions, features = [], []
        for word in target[:, :-1].unbind(1):
            state, context, attention, feature = self.step(word, state, context, memory)
            attentions.append(attention)
            features.append(feature)
        gold = target[:, 1:]
        real = gold != PAD
        features, gold_words = torch.stack(features, 1)[real], gold[real]
        log_p = self.vocabulary_scores(features).log_softmax(1).gather(1, gold_words.unsqueeze(1)).squeeze(1)
        if self.gate is not None:
            copied = (torch.stack(attentions, 1) * (source.unsqueeze(1) == gold.unsqueeze(2))).sum(2)[real]
            gate = self.gate(features).squeeze(1)
            log_p = torch.logaddexp(F.logsigmoid(gate) + log_p, F.logsigmoid(-gate) + copied.clamp_min(1e-9).log())
        return -log_p.sum(), real.sum()

    def next_word(self, word, state, context, memory, source):
        """Probabilities of every word of the vocabulary for the next position."""
        state, context, attention, features = self.step(word, state, context, memory)
        p = self.vocabulary_scores(features).softmax(1)
        if self.gate is not None:
            gate = torch.sigmoid(self.gate(features))
            p = (gate * p).scatter_add(1, source, (1 - gate) * attention)
        return p, state, context


# ---------------------------------------------------------------- generation
@torch.no_grad()
def generate(network, source, parts, beam, no_repeat, max_length=MAX_ANSWER):
    """Beam search for one sample (``beam`` 1 is greedy). No sequence of ``no_repeat`` subwords is written twice."""
    memory, state, context = network.encode(source.unsqueeze(0), parts.unsqueeze(0))
    memory = tuple(item.expand(beam, *item.shape[1:]) for item in memory)
    state, context = tuple(item.expand(beam, -1) for item in state), context.expand(beam, -1)
    sources = source.unsqueeze(0).expand(beam, -1)
    sequences = [[BOS] for _ in range(beam)]
    scores = torch.full((beam,), -math.inf, device=source.device)
    scores[0] = 0.0  # all beams start equal, so only the first one counts in the first step
    finished = []
    for length in range(1, max_length + 1):
        words = torch.tensor([sequence[-1] for sequence in sequences], device=source.device)
        p, state, context = network.next_word(words, state, context, memory, sources)
        log_p = p.clamp_min(1e-12).log()
        log_p[:, [PAD, BOS, SEP]] = -math.inf
        for row, sequence in enumerate(sequences):
            starts, last = range(len(sequence) - no_repeat + 1), sequence[len(sequence) - no_repeat + 1:]
            blocked = [sequence[i + no_repeat - 1] for i in starts if sequence[i:i + no_repeat - 1] == last]
            log_p[row, blocked] = -math.inf
        best, places = (scores.unsqueeze(1) + log_p).flatten().topk(2 * beam)
        kept, origins, kept_scores = [], [], []
        for rank, (score, place) in enumerate(zip(best.tolist(), places.tolist())):
            origin, word = divmod(place, log_p.size(1))
            if score == -math.inf:
                continue
            if word == EOS:
                if rank < beam:  # an end that is not among the best choices does not count
                    finished.append((score / length, sequences[origin][1:]))
            elif len(kept) < beam:
                kept.append(sequences[origin] + [word])
                origins.append(origin)
                kept_scores.append(score)
        finished = sorted(finished, key=lambda item: item[0], reverse=True)[:beam]
        if not kept or (len(finished) == beam and kept_scores[0] / length <= finished[-1][0]):
            break  # the best unfinished answer scores below all the finished ones
        while len(kept) < beam:  # keep the shape; these copies can never win
            kept.append(kept[0])
            origins.append(origins[0])
            kept_scores.append(-math.inf)
        sequences, scores = kept, torch.tensor(kept_scores, device=source.device)
        chosen = torch.tensor(origins, device=source.device)
        state, context = tuple(item[chosen] for item in state), context[chosen]
    if not finished:
        finished = [(score / max_length, sequence[1:]) for score, sequence in zip(scores.tolist(), sequences)]
    return max(finished, key=lambda item: item[0])[1]


# ---------------------------------------------------------------- training
def average_loss(network, batches, device):
    network.eval()
    with torch.no_grad():
        results = [network.loss(*(item.to(device) for item in batch)) for batch in batches]
    return sum(loss.item() for loss, _ in results) / sum(count.item() for _, count in results)


def fit(rows, args):
    """Train on the train split. Returns the best model by validation loss, with its settings and history."""
    rng = random.Random(args.seed)
    dialogues = sorted({row["uid"] for row in rows})
    validation = set(rng.sample(dialogues, round(VALIDATION_SHARE * len(dialogues))))
    tokenizer = train_tokenizer(rows)

    def encode(row):
        answer = tokenizer.encode(row["reference"]).ids[:MAX_ANSWER]
        return *encode_source(tokenizer, row, args.context_tokens), torch.tensor([BOS, *answer, EOS])

    training = [encode(row) for row in rows if row["uid"] not in validation]
    held_out = make_batches([encode(row) for row in rows if row["uid"] in validation], args.batch_size)
    network = PointerGenerator(tokenizer.get_vocab_size(), copy=not args.no_copy).to(args.device)
    optimizer = torch.optim.Adam(network.parameters(), lr=args.learning_rate)
    print(f"{sum(p.numel() for p in network.parameters()) / 1e6:.1f}M parameters, {len(training)} training samples, "
          f"{len(rows) - len(training)} for early stopping", flush=True)

    history, best, since_best, begin = [], None, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        network.train()
        total = count = 0
        for batch in make_batches(training, args.batch_size, rng):
            loss, words = network.loss(*(item.to(args.device) for item in batch))
            optimizer.zero_grad(set_to_none=True)
            (loss / words).backward()
            nn.utils.clip_grad_norm_(network.parameters(), 2.0)
            optimizer.step()
            total, count = total + loss.item(), count + words.item()
        value = average_loss(network, held_out, args.device)
        history.append({"epoch": epoch, "train_loss": round(total / count, 4), "validation_loss": round(value, 4),
                        "seconds": round(time.time() - begin)})
        print(history[-1], flush=True)
        if best is None or value < best["validation_loss"]:
            state = {name: tensor.detach().cpu().clone() for name, tensor in network.state_dict().items()}
            best, since_best = {"epoch": epoch, "validation_loss": value, "state": state}, 0
        else:
            since_best += 1
            for group in optimizer.param_groups:
                group["lr"] /= 2
        if since_best == PATIENCE:
            break
    return {"tokenizer": tokenizer.to_str(), "copy": not args.no_copy, "context_tokens": args.context_tokens,
            "seed": args.seed, "history": history, "best_epoch": best["epoch"], "state": best["state"]}


def load(saved, args):
    """Turn the content of a checkpoint into ``predict``'s model."""
    tokenizer = Tokenizer.from_str(saved["tokenizer"])
    network = PointerGenerator(tokenizer.get_vocab_size(), copy=saved["copy"])
    network.load_state_dict(saved["state"])
    return {"network": network.to(args.device).eval(), "tokenizer": tokenizer, "beam": args.beam,
            "no_repeat": args.no_repeat, "context_tokens": saved["context_tokens"], "device": args.device}


def predict(model, row):
    """Return the teacher answer for one sample, as a string."""
    source, parts = encode_source(model["tokenizer"], row, model["context_tokens"])
    words = generate(model["network"], source.to(model["device"]), parts.to(model["device"]), model["beam"],
                     model["no_repeat"])
    return model["tokenizer"].decode(words)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True, help="split to predict, e.g. dev.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="predictions JSONL")
    parser.add_argument("--train", type=Path, help="train split; needed when --checkpoint does not exist yet")
    parser.add_argument("--checkpoint", type=Path, required=True, help="model file: loaded if it exists, else written")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beam", type=int, default=1, help="beam size (default 1 = greedy)")
    parser.add_argument("--no-repeat", type=int, default=8,
                        help="a sequence of this many subwords is never written twice (default 8)")
    parser.add_argument("--no-copy", action="store_true", help="train without the copy mechanism")
    parser.add_argument("--context-tokens", type=int, default=400, help="subwords of the textbook text (default 400)")
    parser.add_argument("--epochs", type=int, default=30, help="upper limit (default 30)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = read_rows(args.input)
    if args.checkpoint.exists():
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        print(f"Loaded {args.checkpoint} (seed {saved['seed']}, epoch {saved['best_epoch']}), nothing is trained")
    elif args.train:
        train_rows = read_rows(args.train)
        if {row["uid"] for row in train_rows} & {row["uid"] for row in rows}:
            raise ValueError("Some dialogues are in both --train and --input")
        saved = fit(train_rows, args)
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(saved, args.checkpoint)
    else:
        parser.error(f"{args.checkpoint} does not exist, so --train is required")

    model, predictions = load(saved, args), []
    for row in rows:
        visible = {key: value for key, value in row.items() if key != "reference"}
        predictions.append({"id": row["id"], "prediction": normalize(predict(model, visible), "answer")})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as file:
        for row in predictions:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    empty = sum(not row["prediction"] for row in predictions)
    print(f"Wrote {len(predictions)} predictions ({empty} empty) to {args.output}")


if __name__ == "__main__":
    main()
