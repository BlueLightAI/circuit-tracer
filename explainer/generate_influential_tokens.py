from pathlib import Path
import json
import torch
import tqdm
import argparse

from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.replacement_model import load_transcoder_from_hub
from circuit_tracer.graph import compute_edge_influence, compute_node_influence, compute_graph_scores, compute_influence, normalize_matrix

def get_node_description(graph, node_idx):
    n_features = len(graph.selected_features)
    layers = graph.cfg.n_layers
    error_end_idx = n_features + graph.n_pos * layers
    token_end_idx = error_end_idx + len(graph.input_tokens)
    if node_idx < n_features:
        layer, pos, feature_id = graph.active_features[node_idx]
        token_id = graph.input_tokens[pos]
        token_str = tokenizer.decode(token_id).replace("\n","\\n")
        global_feature_id = 16384 * layer + feature_id
        ctx_start = max(0, pos - 10)
        ctx_end = min(len(graph.input_tokens), pos + 10)
        context = graph.input_tokens[ctx_start:ctx_end]
        ctx_string = tokenizer.decode(context).replace("\n","\\n")
        return {"token": token_str, "position": pos.item(), "layer": layer.item(), "error": False, "feature_id": feature_id.item(), "global_feature_id": global_feature_id, "context": ctx_string}
    elif node_idx < error_end_idx:
        layer, pos = divmod(node_idx - n_features, graph.n_pos)
        token_id = graph.input_tokens[pos]
        token_str = tokenizer.decode(token_id).replace("\n","\\n")
        ctx_start = max(0, pos - 10)
        ctx_end = min(len(graph.input_tokens), pos + 10)
        context = graph.input_tokens[ctx_start:ctx_end]
        ctx_string = tokenizer.decode(context).replace("\n","\\n")
        return {"token": token_str, "position": pos, "layer": layer, "error": True, "feature_id": None, "global_feature_id": None, "context": ctx_string}
    elif node_idx < token_end_idx:
        pos = node_idx - error_end_idx
        token_id = graph.input_tokens[pos]
        token_str = tokenizer.decode(token_id).replace("\n","\\n")
        ctx_start = max(0, pos - 10)
        ctx_end = min(len(graph.input_tokens), pos + 10)
        context = graph.input_tokens[ctx_start:ctx_end]
        ctx_string = tokenizer.decode(context).replace("\n","\\n")
        return {"token": token_str, "position": pos, "layer": None, "error": False, "feature_id": None, "global_feature_id": None, "context": ctx_string}
    else:
        return "logit"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate influential tokens from claim prompts")
    parser.add_argument("input", type=Path, help="Path to input JSON with prompts")
    parser.add_argument("output", type=Path, help="Path to write output JSON of influential nodes")
    args = parser.parse_args()

    model_name = 'Qwen/Qwen3-0.6B'
    transcoder_name = 'bluelightai-dev/clt-Qwen3-0.6B-Base-16k-test'
    transcoder, config = load_transcoder_from_hub(transcoder_name, dtype=torch.bfloat16, lazy_decoder=True)
    model = ReplacementModel.from_pretrained_and_transcoders(model_name, transcoder, dtype=torch.bfloat16, )
    tokenizer = model.tokenizer

    with args.input.open("r") as f:
        claim_prompts = json.load(f)

    influential_nodes = []
    for prompt in tqdm.tqdm(claim_prompts["prompts"]):
        tokenized_coverage_prompt = tokenizer(prompt, add_special_tokens=True, return_tensors="pt").input_ids
        coverage_graph = attribute(
            prompt=tokenized_coverage_prompt,#[:, :1111],
            model=model,
            max_n_logits=2,
            desired_logit_prob=0.9,
            batch_size=32,
            max_feature_nodes=4096,
            offload=None,
            verbose=True
        )

        for token_id, token_prob in zip(coverage_graph.logit_tokens, coverage_graph.logit_probabilities):
            tok = tokenizer.convert_ids_to_tokens([token_id])
            print(f"{tok} ({token_prob:.3f})")

        logit_weights = torch.zeros(coverage_graph.adjacency_matrix.shape[0])
        logit_weights[-1] = 1
        node_inf = compute_node_influence(coverage_graph.adjacency_matrix, logit_weights)

        top_nodes = torch.topk(node_inf, k=100).indices
        node_descriptions = [get_node_description(coverage_graph, node_idx.item()) for node_idx in top_nodes]
        influential_nodes.append(node_descriptions)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(influential_nodes, f)