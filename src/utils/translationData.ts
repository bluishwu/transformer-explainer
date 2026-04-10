/**
 * translationData.ts
 * ──────────────────
 * Core inference utilities for the MarianMT (opus-mt-en-fr) Encoder-Decoder model.
 *
 * Mirrors the role of `data.ts` (which handles GPT-2) but for Seq2Seq translation:
 *
 *   loadMarianModel()         – Download ONNX files via @xenova/transformers,
 *                               expose the raw encoder / decoder ONNX sessions.
 *   loadMarianTokenizer()     – Load the MarianTokenizer.
 *   tokenizeSource()          – Tokenise English source text → token IDs + display tokens.
 *   runEncoder()              – Single encoder forward pass → hidden states.
 *   runDecoderStep()          – One autoregressive decoder step → logits + new KV cache.
 *   computeProbabilities()    – Convert logits to top-K probability distribution.
 *   runTranslation()          – Orchestrates the full encoder + decoder loop, writes
 *                               results into the Svelte stores in translationStore.ts.
 *
 * Phase-1 limitations (to be lifted in later phases):
 *   • Standard Xenova ONNX exports do NOT include attention-weight output nodes.
 *     `selfAttentions` and `crossAttentions` fields are therefore null for now.
 *   • A custom re-export with `optimum --task seq2seq-lm --attn-implementation eager
 *     --output-attentions` is planned for Phase 3 to unlock full QKV visualisation.
 */

import * as ort from 'onnxruntime-web';
import { AutoTokenizer, MarianMTModel, pipeline } from '@xenova/transformers';
import { get } from 'svelte/store';
import {
	MARIAN_CONFIG,
	ONNX_ENCODER_INPUTS,
	ONNX_ENCODER_OUTPUTS,
	ONNX_DECODER_INPUTS,
	KV_CACHE_PAST_PREFIX,
	KV_CACHE_PRESENT_PREFIX
} from './marianConfig';
import {
	encoderModelSession,
	decoderModelSession,
	marianTokenizer,
	isMarianModelLoading,
	isMarianModelLoaded,
	marianLoadError,
	marianLoadProgress,
	sourceTokens,
	sourceTokenIds,
	encoderData,
	decoderSteps,
	targetTokens,
	targetTokenIds,
	currentDecoderStep,
	isTranslationRunning,
	translationComplete
} from '~/store/translationStore';

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Safely decode a single token ID to a display string.
 * Falls back to `[id]` on error so the UI never crashes.
 */
function safeDecodeToken(tokenizer: any, tokenId: number): string {
	try {
		return tokenizer.decode([tokenId], { skip_special_tokens: false }) || `[${tokenId}]`;
	} catch {
		return `[${tokenId}]`;
	}
}

/**
 * Convert a plain number[] into a BigInt64Array for int64 ONNX tensors.
 */
function toInt64Tensor(ids: number[], shape: number[]): ort.Tensor {
	return new ort.Tensor('int64', BigInt64Array.from(ids.map(BigInt)), shape);
}

// ─────────────────────────────────────────────────────────────────────────────
// Tokeniser
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Download and cache the MarianTokenizer, then write it to the store.
 * Safe to call multiple times – @xenova/transformers caches locally.
 */
export async function loadMarianTokenizer(): Promise<any> {
	const tokenizer = await AutoTokenizer.from_pretrained(MARIAN_CONFIG.modelId);
	marianTokenizer.set(tokenizer);
	return tokenizer;
}

/**
 * Tokenise English source text.
 *
 * MarianTokenizer appends `</s>` automatically, so the returned array already
 * contains the EOS sentinel that the encoder expects.
 *
 * Returns:
 *   inputIds      – raw token IDs (including EOS)
 *   attentionMask – 1 for every real token  (no padding in single-sentence mode)
 *   tokens        – human-readable subword strings, one per ID
 */
export function tokenizeSource(
	tokenizer: any,
	text: string
): { inputIds: number[]; attentionMask: number[]; tokens: string[] } {
	const encoding = tokenizer(text.trim(), { return_tensors: 'np' });

	const inputIds = Array.from(encoding.input_ids.data as BigInt64Array).map(Number);
	const attentionMask = Array.from(encoding.attention_mask.data as BigInt64Array).map(Number);

	// Decode each token individually to get clean display strings
	const tokens = inputIds.map((id) => safeDecodeToken(tokenizer, id));

	return { inputIds, attentionMask, tokens };
}

// ─────────────────────────────────────────────────────────────────────────────
// Model loading
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Access the internal ONNX InferenceSession objects from a loaded @xenova/transformers
 * model instance.
 *
 * @xenova/transformers v2 Seq2SeqLM models (MarianMT, T5, BART …) store:
 *   model.session                  – encoder_model.onnx
 *   model.decoder_merged_session   – decoder_model_merged.onnx  (if it exists)
 *   model.decoder_session          – decoder_model.onnx          (fallback)
 *   model.decoder_with_past_session – decoder_with_past_model.onnx
 *
 * We prefer the merged decoder because it handles both the "first step" (no KV cache)
 * and "subsequent steps" (with KV cache) via the `use_cache_branch` boolean input.
 */
function extractSessions(model: any): {
	encoderSession: ort.InferenceSession;
	decoderSession: ort.InferenceSession;
	hasMergedDecoder: boolean;
} {
	const encSession =
		model.session ??
		model.encoder_session ??
		model.encoder_model?.session ??
		null;

	const decMerged =
		model.decoder_merged_session ??
		model.decoder_model_merged_session ??
		null;

	const decSeparate =
		model.decoder_session ??
		model.decoder_model?.session ??
		null;

	const decSession = decMerged ?? decSeparate;

	if (!encSession) {
		throw new Error(
			'[translationData] Could not locate the encoder ONNX session on the model object. ' +
			'The @xenova/transformers internal API may have changed in this version. ' +
			'Known properties: ' + Object.keys(model).join(', ')
		);
	}
	if (!decSession) {
		throw new Error(
			'[translationData] Could not locate the decoder ONNX session on the model object. ' +
			'Checked: decoder_merged_session, decoder_session, decoder_model.session. ' +
			'Known properties: ' + Object.keys(model).join(', ')
		);
	}

	return { encoderSession: encSession, decoderSession: decSession, hasMergedDecoder: !!decMerged };
}

/**
 * Load the MarianMT model via @xenova/transformers (downloads + caches ONNX files),
 * then extract and store the raw encoder and decoder InferenceSession objects.
 *
 * Call once during app initialisation.  Safe to call again – ONNX files are cached.
 */
export async function loadMarianModel(): Promise<{
	encoderSession: ort.InferenceSession;
	decoderSession: ort.InferenceSession;
	hasMergedDecoder: boolean;
}> {
	isMarianModelLoading.set(true);
	isMarianModelLoaded.set(false);
	marianLoadError.set(null);
	marianLoadProgress.set(0);

	try {
		// Use the pipeline factory – it ensures correct model class selection and
		// sets up the generation_config automatically.
		marianLoadProgress.set(10);

		// Cast to `any` to avoid a TypeScript false-positive where the @xenova/transformers
		// PipelineType union inadvertently overlaps with SvelteKit's generated route-path types.
		const translationPipeline = await (pipeline as any)(
			'translation',
			MARIAN_CONFIG.modelId,
			{
				// Use quantised weights to keep download size ~75 MB instead of ~300 MB
				quantized: MARIAN_CONFIG.useQuantized,
				// Progress callback (fires during file downloads)
				progress_callback: (p: any) => {
					if (p?.progress != null) {
						// p.progress is 0–100 for the current file; approximate overall progress
						marianLoadProgress.set(Math.round(10 + p.progress * 0.9));
					}
				}
			}
		);

		marianLoadProgress.set(95);

		// The pipeline wraps the underlying model
		const model = translationPipeline.model;

		const { encoderSession, decoderSession, hasMergedDecoder } = extractSessions(model);

		encoderModelSession.set(encoderSession);
		decoderModelSession.set(decoderSession);

		marianLoadProgress.set(100);
		isMarianModelLoaded.set(true);

		// Store a reference to the tokenizer too (pipeline already loaded it)
		const tokenizer = translationPipeline.tokenizer;
		marianTokenizer.set(tokenizer);

		return { encoderSession, decoderSession, hasMergedDecoder };
	} catch (err: any) {
		marianLoadError.set(err?.message ?? String(err));
		throw err;
	} finally {
		isMarianModelLoading.set(false);
	}
}

// ─────────────────────────────────────────────────────────────────────────────
// Encoder forward pass
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Run a single encoder forward pass and return structured data.
 *
 * Output shape:  hiddenStates[seqLen][hiddenDim]
 *
 * Phase-3 extension point: custom ONNX export will add
 *   selfAttentions[layer][head][seqLen][seqLen]
 * but the standard Xenova export only exposes last_hidden_state.
 */
export async function runEncoder(
	inputIds: number[],
	attentionMask: number[]
): Promise<EncoderData> {
	const session = get(encoderModelSession);
	if (!session) throw new Error('[translationData] Encoder session not initialised. Call loadMarianModel() first.');

	const seqLen = inputIds.length;
	const hiddenDim = MARIAN_CONFIG.hiddenDim;

	const result = await session.run({
		[ONNX_ENCODER_INPUTS.input_ids]: toInt64Tensor(inputIds, [1, seqLen]),
		[ONNX_ENCODER_INPUTS.attention_mask]: toInt64Tensor(attentionMask, [1, seqLen])
	});

	const lhsOut = result[ONNX_ENCODER_OUTPUTS.last_hidden_state];
	if (!lhsOut) {
		const available = Object.keys(result).join(', ');
		throw new Error(
			`[translationData] Encoder output "last_hidden_state" not found. ` +
			`Available outputs: ${available}`
		);
	}

	const raw = Array.from(lhsOut.data as Float32Array);

	// Reshape float32 buffer → [seqLen][hiddenDim]
	const hiddenStates: number[][] = Array.from({ length: seqLen }, (_, i) =>
		raw.slice(i * hiddenDim, (i + 1) * hiddenDim)
	);

	return {
		hiddenStates, //   [seqLen][hiddenDim]  – exact model values
		rawTensor: lhsOut, //   keep as ORT Tensor so decoder can consume it without copying
		dims: lhsOut.dims as number[], // [1, seqLen, hiddenDim]
		// ── Phase-3 placeholders ──────────────────────────────
		// Will be populated once a custom ONNX with output_attentions=True is available.
		selfAttentions: null //   [layer][head][seqLen][seqLen]
	};
}

// ─────────────────────────────────────────────────────────────────────────────
// Decoder step
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Run one decoder forward pass and return the next-token logits.
 *
 * Handles two cases automatically:
 *   1. First step  (pastKeyValues == null):  passes the full decoder input sequence.
 *   2. Later steps (pastKeyValues != null):  passes only the last token ID; the KV
 *      cache in pastKeyValues supplies context for earlier positions.
 *
 * For the *merged* decoder (decoder_model_merged.onnx), a boolean `use_cache_branch`
 * input selects which computation path to take:
 *   false → "no cache" path (first step)
 *   true  → "with cache" path (subsequent steps)
 *
 * Returns:
 *   logits          – float32[vocabSize] for the last decoder position
 *   vocabSize       – vocabulary size (read from ONNX output shape)
 *   pastKeyValues   – updated KV cache to pass to the next step
 *   crossAttentions – null in Phase 1  (Phase 3 will populate)
 *   selfAttentions  – null in Phase 1  (Phase 3 will populate)
 */
export async function runDecoderStep(
	encoderHiddenState: ort.Tensor,
	encoderAttentionMask: number[],
	decoderInputIds: number[],
	pastKeyValues: PastKeyValues | null
): Promise<DecoderStepResult> {
	const session = get(decoderModelSession);
	if (!session) throw new Error('[translationData] Decoder session not initialised. Call loadMarianModel() first.');

	const encSeqLen = encoderAttentionMask.length;
	const usePast = pastKeyValues != null && Object.keys(pastKeyValues).length > 0;

	// When the KV cache is active, only feed the last token to the decoder.
	const decoderIds = usePast ? [decoderInputIds[decoderInputIds.length - 1]] : decoderInputIds;
	const decInputLen = decoderIds.length;

	// ── Build input feeds ────────────────────────────────────────
	const feeds: Record<string, ort.Tensor> = {
		[ONNX_DECODER_INPUTS.input_ids]: toInt64Tensor(decoderIds, [1, decInputLen]),
		encoder_hidden_states: encoderHiddenState,
		[ONNX_DECODER_INPUTS.encoder_attention_mask]: toInt64Tensor(encoderAttentionMask, [1, encSeqLen])
	};

	// Inject the merged-decoder branch selector if the session accepts it.
	// We do a best-effort check via the session input names (not always accessible),
	// and fall back to always sending it (the standard merged model accepts it).
	feeds[ONNX_DECODER_INPUTS.use_cache_branch] = new ort.Tensor('bool', [usePast], [1]);

	// Inject past key-value tensors for subsequent steps
	if (usePast && pastKeyValues) {
		for (const [name, tensor] of Object.entries(pastKeyValues)) {
			feeds[name] = tensor;
		}
	}

	// ── Run ─────────────────────────────────────────────────────
	const result = await session.run(feeds);

	// ── Extract logits ───────────────────────────────────────────
	const logitsTensor = result['logits'];
	if (!logitsTensor) {
		throw new Error(
			'[translationData] Decoder did not return "logits". ' +
			'Available outputs: ' + Object.keys(result).join(', ')
		);
	}

	const vocabSize = logitsTensor.dims[2] as number;
	const allLogits = Array.from(logitsTensor.data as Float32Array);

	// Logits for the last decoder position
	const lastTokenLogits = allLogits.slice((decInputLen - 1) * vocabSize, decInputLen * vocabSize);

	// ── Extract new KV cache ─────────────────────────────────────
	// The merged decoder outputs "present.N.decoder.key" etc.
	// We rename them to "past_key_values.N.decoder.key" for the next call.
	const newPastKeyValues: PastKeyValues = {};
	for (const [key, tensor] of Object.entries(result)) {
		if (key.startsWith(KV_CACHE_PRESENT_PREFIX)) {
			const pastKey = key.replace(KV_CACHE_PRESENT_PREFIX, KV_CACHE_PAST_PREFIX);
			newPastKeyValues[pastKey] = tensor as ort.Tensor;
		}
	}

	return {
		logits: lastTokenLogits,
		vocabSize,
		pastKeyValues: newPastKeyValues,
		// Phase-3 placeholders – will carry [layer][head][dec_seq][enc_seq] once
		// a custom ONNX export with output_attentions=True is available.
		crossAttentions: null,
		selfAttentions: null
	};
}

// ─────────────────────────────────────────────────────────────────────────────
// Probability helpers
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Convert raw logits to a top-K probability distribution.
 * Mirrors the `topKSampling` function in data.ts.
 */
export function computeProbabilities(
	tokenizer: any,
	logits: number[],
	temperature: number,
	topK = 50
): TranslationProbability[] {
	// Sort descending by logit value, keep top-K
	const indexed = logits.map((logit, id) => ({ tokenId: id, logit }));
	indexed.sort((a, b) => b.logit - a.logit);
	const topItems = indexed.slice(0, topK);

	// Temperature scaling
	const scaledLogits = topItems.map((item) => item.logit / Math.max(temperature, 1e-8));

	// Numerically-stable softmax
	const maxVal = Math.max(...scaledLogits);
	const expLogits = scaledLogits.map((l) => Math.exp(l - maxVal));
	const sumExp = expLogits.reduce((a, b) => a + b, 0);
	const probs = expLogits.map((e) => e / sumExp);

	return topItems.map((item, i) => ({
		rank: i,
		tokenId: item.tokenId,
		token: safeDecodeToken(tokenizer, item.tokenId),
		logit: item.logit,
		scaledLogit: scaledLogits[i],
		expLogit: expLogits[i],
		probability: probs[i]
	}));
}

// ─────────────────────────────────────────────────────────────────────────────
// Full translation pipeline
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Run the complete English→French translation pipeline in an autoregressive loop.
 *
 * Writes intermediate state to the Svelte translation stores after each token so
 * that the UI can update reactively during generation.
 *
 * @param tokenizer       – Loaded MarianTokenizer (from loadMarianTokenizer / store)
 * @param sourceText      – English input string
 * @param temperature     – Softmax temperature (default 1.0 = greedy argmax)
 * @param maxNewTokens    – Hard generation limit (default from MARIAN_CONFIG)
 * @param onStepComplete  – Optional callback fired after each decoder step,
 *                          useful for step-through / debugging UI
 */
export async function runTranslation({
	tokenizer,
	sourceText,
	temperature = MARIAN_CONFIG.temperature,
	maxNewTokens = MARIAN_CONFIG.maxNewTokens,
	onStepComplete
}: {
	tokenizer: any;
	sourceText: string;
	temperature?: number;
	maxNewTokens?: number;
	onStepComplete?: (step: DecoderStepData) => void;
}): Promise<void> {
	isTranslationRunning.set(true);
	translationComplete.set(false);
	decoderSteps.set([]);
	targetTokens.set([]);
	targetTokenIds.set([]);

	try {
		// ── 1. Tokenise source text ──────────────────────────────
		const { inputIds, attentionMask, tokens } = tokenizeSource(tokenizer, sourceText);
		sourceTokens.set(tokens);
		sourceTokenIds.set(inputIds);

		// ── 2. Encoder forward pass ──────────────────────────────
		const encData = await runEncoder(inputIds, attentionMask);
		encoderData.set(encData);

		// ── 3. Initialise decoder state ──────────────────────────
		// MarianMT uses pad_token_id as decoder_start_token_id
		const decoderStartId: number =
			tokenizer.pad_token_id ?? tokenizer.model?.pad_token_id ?? MARIAN_CONFIG.padTokenId;

		let generatedIds: number[] = [decoderStartId];
		let generatedTokens: string[] = [safeDecodeToken(tokenizer, decoderStartId)];
		let pastKV: PastKeyValues | null = null;
		const steps: DecoderStepData[] = [];

		// ── 4. Autoregressive decoding loop ─────────────────────
		for (let step = 0; step < maxNewTokens; step++) {
			// Run one decoder forward pass
			const stepResult = await runDecoderStep(
				encData.rawTensor,
				attentionMask,
				generatedIds,
				pastKV
			);

			// Compute probability distribution over vocabulary
			const probs = computeProbabilities(tokenizer, stepResult.logits, temperature);

			// Greedy selection: pick the highest-probability token
			const chosen = probs[0];

			// Assemble step data
			const stepData: DecoderStepData = {
				stepIndex: step,
				generatedTokenId: chosen.tokenId,
				generatedToken: chosen.token,
				probability: chosen.probability,
				topProbabilities: probs,
				decoderInputIds: [...generatedIds], // snapshot before appending
				decoderTokens: [...generatedTokens],
				crossAttentions: stepResult.crossAttentions, // null in Phase 1
				selfAttentions: stepResult.selfAttentions //   null in Phase 1
			};

			steps.push(stepData);
			// Reactive store update – UI refreshes after each token
			decoderSteps.update((s) => [...s, stepData]);
			currentDecoderStep.set(step);

			onStepComplete?.(stepData);

			// Append chosen token to running sequence
			generatedIds = [...generatedIds, chosen.tokenId];
			generatedTokens = [...generatedTokens, chosen.token];

			// Roll KV cache forward
			pastKV = stepResult.pastKeyValues;

			// Stop at EOS
			if (chosen.tokenId === MARIAN_CONFIG.eosTokenId) {
				break;
			}
		}

		// ── 5. Finalise ─────────────────────────────────────────
		targetTokenIds.set(generatedIds);
		targetTokens.set(generatedTokens);
		translationComplete.set(true);
	} finally {
		isTranslationRunning.set(false);
	}
}

// ─────────────────────────────────────────────────────────────────────────────
// Temperature re-scoring (mirrors adjustTemperature in data.ts)
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Re-compute probabilities for an already-completed decoder step using a
 * different temperature, without re-running the model.
 * Updates the probabilities field of the stored DecoderStepData in place.
 */
export function adjustStepTemperature(
	tokenizer: any,
	stepData: DecoderStepData,
	newTemperature: number
): DecoderStepData {
	// Re-derive raw logits from the existing (unscaled) logit values
	const rawLogits = stepData.topProbabilities.map((p) => p.logit);
	// Reconstruct a sparse logit array for computeProbabilities
	// (only top-50 are stored, so we work within that set)
	const topK = stepData.topProbabilities.length;
	const mockLogits = new Array(MARIAN_CONFIG.vocabSize).fill(-Infinity);
	stepData.topProbabilities.forEach((p) => (mockLogits[p.tokenId] = p.logit));

	const newProbs = computeProbabilities(tokenizer, mockLogits, newTemperature, topK);
	return { ...stepData, topProbabilities: newProbs };
}
