type Flow = {
	type?: 'path' | 'node';
	id: string;
	from?: string;
	to?: string;
	match?: boolean;
	arrow?: boolean;
	anchor?: { from?: 'l' | 'r' | 't' | 'b'; to?: 'l' | 'r' | 't' | 'b' };
	stroke?: { width?: number };
	transition?: gsap.TweenVars & { position?: gsap.Position };
	curve?: 'vh' | 'hv';
};

type MatrixData = number[][];

type ModelMetaData = {
	layer_num: number;
	attention_head_num: number;
	dimension: number;
	chunkTotal?: number;
};

type HighlightedToken = {
	index: number | string | null;
	value?: string | null;
	fix?: boolean;
};

type HighlightedHead = {
	index: number | string | null;
	value?: string | null;
	fix?: boolean;
};

type ExpandedBlock = { id: number | string | null };

type Probability = {
	rank: number;
	tokenId: number;
	token: string;
	logit: number;
	scaledLogit: number;
	expLogit: number;
	probability: number;
	topKLogit?: number;
	topPProbability?: number;
	cumulativeProbability?: number;
	cutoffIndex?: number;
};
type Probabilities = Probability[];
type ModelData = {
	logits: number[];
	outputs: Record<string, { data: number[][]; dims: number[]; size: number }>;
	probabilities: Probabilities;
	sampled: Probability;
};

type Sampling = { type: 'top-k' | 'top-p'; value: number };

// ─────────────────────────────────────────────────────────────────────────────
// Encoder-Decoder (MarianMT) types
// Added for Phase 1 of the Encoder-Decoder visualisation extension.
// ─────────────────────────────────────────────────────────────────────────────

/**
 * KV-cache tensors keyed by the ONNX tensor name they should be passed as.
 * Keys look like "past_key_values.0.decoder.key", "past_key_values.0.encoder.key", etc.
 */
type PastKeyValues = Record<string, import('onnxruntime-web').Tensor>;

/**
 * Data returned by a single encoder forward pass.
 *
 * hiddenStates  [seqLen][hiddenDim]  – contextualised source representations
 * rawTensor                          – the ORT Tensor so it can be fed directly
 *                                      to the decoder without data copying
 * dims                               – raw ONNX shape [batch, seqLen, hiddenDim]
 * selfAttentions                     – null in Phase 1; will be
 *                                      [layer][head][seqLen][seqLen] once a
 *                                      custom ONNX with output_attentions=True
 *                                      is available (Phase 3)
 */
type EncoderData = {
	hiddenStates: number[][];
	rawTensor: import('onnxruntime-web').Tensor;
	dims: number[];
	selfAttentions: number[][][][] | null;
};

/**
 * Data returned by a single decoder step (one token generation).
 *
 * logits         float32[vocabSize]  – raw next-token logit scores
 * vocabSize                          – vocabulary size read from ONNX dims
 * pastKeyValues                      – updated KV cache for the next step
 * crossAttentions                    – null in Phase 1; will be
 *                                      [layer][head][decSeq][encSeq] in Phase 3
 * selfAttentions                     – null in Phase 1; will be
 *                                      [layer][head][decSeq][decSeq] in Phase 3
 */
type DecoderStepResult = {
	logits: number[];
	vocabSize: number;
	pastKeyValues: PastKeyValues;
	crossAttentions: number[][][][] | null;
	selfAttentions: number[][][][] | null;
};

/**
 * Top-K probability entry for a single candidate token.
 * Mirrors the `Probability` type used by the GPT-2 visualisation.
 */
type TranslationProbability = {
	rank: number;
	tokenId: number;
	token: string;
	logit: number;
	scaledLogit: number;
	expLogit: number;
	probability: number;
};

/**
 * Snapshot of everything that happened during one decoder step.
 * Stored in the `decoderSteps` Svelte store; one entry per generated token.
 *
 * stepIndex         0-based position in the generated sequence
 * generatedTokenId  the chosen (greedy) token ID
 * generatedToken    its display string
 * probability       softmax probability of the chosen token
 * topProbabilities  top-K distribution (for the probability bar chart)
 * decoderInputIds   full decoder input IDs *before* appending this token
 * decoderTokens     display strings for decoderInputIds
 * crossAttentions   null in Phase 1 (Phase 3: [layer][head][decSeq][encSeq])
 * selfAttentions    null in Phase 1 (Phase 3: [layer][head][decSeq][decSeq])
 */
type DecoderStepData = {
	stepIndex: number;
	generatedTokenId: number;
	generatedToken: string;
	probability: number;
	topProbabilities: TranslationProbability[];
	decoderInputIds: number[];
	decoderTokens: string[];
	crossAttentions: number[][][][] | null;
	selfAttentions: number[][][][] | null;
};
