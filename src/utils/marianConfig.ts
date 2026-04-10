/**
 * Configuration constants for Helsinki-NLP/opus-mt-en-fr (MarianMT)
 *
 * This model closely follows the original "Attention is All You Need" architecture:
 *   - 6 Encoder layers  (bidirectional self-attention)
 *   - 6 Decoder layers  (masked self-attention + cross-attention)
 *   - 8 attention heads per layer
 *   - 512 hidden dimensions
 *   - 2048 feed-forward dimensions
 *
 * Hosted on HuggingFace as "Xenova/opus-mt-en-fr" with pre-exported ONNX files,
 * loaded automatically by @xenova/transformers in the browser.
 *
 * Phase 3 note: The standard Xenova ONNX export does NOT include attention-weight
 * output nodes.  A custom re-export via `optimum` with `output_attentions=True` is
 * required for full QKV / attention visualisation (planned for Phase 3).
 */

// ─────────────────────────────────────────────────────────────────────────────
// Model identity
// ─────────────────────────────────────────────────────────────────────────────

export const MARIAN_MODEL_ID = 'Xenova/opus-mt-en-fr';

// ─────────────────────────────────────────────────────────────────────────────
// Architecture hyperparameters
// ─────────────────────────────────────────────────────────────────────────────

export const MARIAN_CONFIG = {
	modelId: MARIAN_MODEL_ID,

	// Number of encoder / decoder transformer blocks
	encoderLayers: 6,
	decoderLayers: 6,

	// Multi-head attention
	attentionHeads: 8,

	// Embedding / hidden dimension  (d_model in the paper)
	hiddenDim: 512,

	// Feed-forward inner dimension  (d_ff in the paper)
	ffnDim: 2048,

	// Maximum sequence length the positional encoding supports
	maxPositionEmbeddings: 512,

	// Vocabulary size (shared encoder + decoder vocab for MarianMT)
	vocabSize: 60307,

	// ── Special token IDs ──────────────────────────────────────
	padTokenId: 65000, // <pad>  – also used as decoder_start_token_id
	eosTokenId: 0, //  </s>  – end-of-sequence; stop generation here
	unkTokenId: 1, //  <unk>

	// ── Generation defaults ────────────────────────────────────
	maxNewTokens: 100,
	temperature: 1.0,

	// Use the 8-bit quantised ONNX weights (~75 MB) instead of fp32 (~300 MB)
	useQuantized: true,

	// Attention head dimension  (hiddenDim / attentionHeads)
	get headDim() {
		return this.hiddenDim / this.attentionHeads; // 64
	}
} as const;

// ─────────────────────────────────────────────────────────────────────────────
// Metadata object – mirrors the shape of `modelMetaMap` in src/store/index.ts
// so that existing visualisation helpers can be reused on encoder/decoder data.
// ─────────────────────────────────────────────────────────────────────────────

export const MARIAN_ENCODER_META: ModelMetaData = {
	layer_num: MARIAN_CONFIG.encoderLayers, // 6
	attention_head_num: MARIAN_CONFIG.attentionHeads, // 8
	dimension: MARIAN_CONFIG.hiddenDim // 512
};

export const MARIAN_DECODER_META: ModelMetaData = {
	layer_num: MARIAN_CONFIG.decoderLayers, // 6
	attention_head_num: MARIAN_CONFIG.attentionHeads, // 8
	dimension: MARIAN_CONFIG.hiddenDim // 512
};

// ─────────────────────────────────────────────────────────────────────────────
// ONNX tensor name conventions used by the Xenova/opus-mt-en-fr export
// ─────────────────────────────────────────────────────────────────────────────

export const ONNX_ENCODER_INPUTS = {
	input_ids: 'input_ids', // int64  [batch, enc_seq_len]
	attention_mask: 'attention_mask' // int64  [batch, enc_seq_len]
} as const;

export const ONNX_ENCODER_OUTPUTS = {
	last_hidden_state: 'last_hidden_state' // float32 [batch, enc_seq_len, hiddenDim]
} as const;

export const ONNX_DECODER_INPUTS = {
	input_ids: 'input_ids', //          int64    [batch, dec_seq_len]
	encoder_hidden_states: 'encoder_hidden_states', // float32 [batch, enc_seq_len, hiddenDim]
	encoder_attention_mask: 'encoder_attention_mask', // int64    [batch, enc_seq_len]
	use_cache_branch: 'use_cache_branch' //      bool     [1]  – merged decoder flag
} as const;

export const ONNX_DECODER_OUTPUTS = {
	logits: 'logits' // float32 [batch, dec_seq_len, vocabSize]
	// present.N.decoder.key / present.N.decoder.value  – new KV cache entries
	// present.N.encoder.key / present.N.encoder.value  – encoder KV (first step only)
} as const;

// Prefix used for past / present key-value cache tensors
export const KV_CACHE_PAST_PREFIX = 'past_key_values';
export const KV_CACHE_PRESENT_PREFIX = 'present';
