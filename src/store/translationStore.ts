/**
 * translationStore.ts
 * ───────────────────
 * Svelte stores for the Encoder-Decoder (MarianMT) translation visualisation.
 *
 * Deliberately kept in a separate file from src/store/index.ts (GPT-2 stores)
 * so the two models can coexist without coupling.
 *
 * Store hierarchy
 * ───────────────
 *   Model loading
 *     encoderModelSession / decoderModelSession / marianTokenizer
 *     isMarianModelLoading / isMarianModelLoaded / marianLoadError / marianLoadProgress
 *
 *   Source (Encoder) input
 *     sourceText / sourceTokens / sourceTokenIds
 *
 *   Encoder output
 *     encoderData                   – EncoderData (hidden states, null attentions in Ph 1)
 *
 *   Decoder / generation state
 *     decoderSteps                  – DecoderStepData[] (grows during generation)
 *     currentDecoderStep            – index of the step shown in the UI
 *     currentStepData               – derived: decoderSteps[currentDecoderStep]
 *     isTranslationRunning
 *     translationComplete
 *     targetTokens / targetTokenIds
 *     translatedText                – derived: human-readable final string
 *
 *   Visualisation controls
 *     encoder*  – which layer / head to display in the Encoder panel
 *     decoderSelfAttn*  – which layer / head for Decoder masked self-attention
 *     crossAttn*        – which layer / head for Cross-Attention
 *     hoveredCrossAttnCell / highlightedSourceToken / highlightedTargetToken
 *
 *   Layout
 *     isEncoderExpanded / isCrossAttnExpanded / isStepThroughMode
 */

import { writable, derived } from 'svelte/store';
import type * as ort from 'onnxruntime-web';
import { MARIAN_CONFIG, MARIAN_ENCODER_META, MARIAN_DECODER_META } from '~/utils/marianConfig';

// ─────────────────────────────────────────────────────────────────────────────
// ONNX sessions & tokeniser
// ─────────────────────────────────────────────────────────────────────────────

/** Raw ONNX InferenceSession for the encoder (encoder_model.onnx) */
export const encoderModelSession = writable<ort.InferenceSession | null>(null);

/** Raw ONNX InferenceSession for the decoder (decoder_model_merged.onnx or decoder_model.onnx) */
export const decoderModelSession = writable<ort.InferenceSession | null>(null);

/** Whether the loaded decoder is the merged variant (handles first + subsequent steps). */
export const hasMergedDecoder = writable<boolean>(true);

/** Loaded MarianTokenizer instance */
export const marianTokenizer = writable<any>(null);

// ─────────────────────────────────────────────────────────────────────────────
// Model loading state
// ─────────────────────────────────────────────────────────────────────────────

export const isMarianModelLoading = writable<boolean>(false);
export const isMarianModelLoaded = writable<boolean>(false);
export const marianLoadError = writable<string | null>(null);

/** Download / initialisation progress 0–100 */
export const marianLoadProgress = writable<number>(0);

// ─────────────────────────────────────────────────────────────────────────────
// Source (Encoder) input
// ─────────────────────────────────────────────────────────────────────────────

/** English source text entered by the user */
export const sourceText = writable<string>('The cat sits on the mat.');

/**
 * Display-friendly subword tokens for the source sequence
 * (one string per token ID, including EOS sentinel at the end)
 */
export const sourceTokens = writable<string[]>([]);

/** Raw integer token IDs for the source sequence */
export const sourceTokenIds = writable<number[]>([]);

// ─────────────────────────────────────────────────────────────────────────────
// Encoder output
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Full output of the encoder forward pass.
 * hiddenStates[token][dim] gives the contextualised embedding for each source token.
 * selfAttentions is null in Phase 1; will carry [layer][head][seq][seq] in Phase 3.
 */
export const encoderData = writable<EncoderData | null>(null);

// ─────────────────────────────────────────────────────────────────────────────
// Decoder / translation state
// ─────────────────────────────────────────────────────────────────────────────

/** True while the autoregressive decoding loop is running */
export const isTranslationRunning = writable<boolean>(false);

/** True once the generation loop has finished (EOS or max length reached) */
export const translationComplete = writable<boolean>(false);

/**
 * All decoder steps produced so far, in generation order.
 * Each entry contains the chosen token, its probability, and the top-K distribution.
 * This store grows reactively during generation so the UI can stream results.
 */
export const decoderSteps = writable<DecoderStepData[]>([]);

/** Index of the step currently displayed in the visualisation (0-based) */
export const currentDecoderStep = writable<number>(0);

/**
 * Derived: the DecoderStepData for the currently selected step.
 * Returns null if no steps have been generated yet.
 */
export const currentStepData = derived(
	[decoderSteps, currentDecoderStep],
	([$steps, $idx]) => $steps[$idx] ?? null
);

/** Final generated token sequence (IDs) – set once generation is complete */
export const targetTokenIds = writable<number[]>([]);

/** Final generated token sequence (display strings) */
export const targetTokens = writable<string[]>([]);

/**
 * Derived: human-readable translated string, strips pad/eos tokens.
 */
export const translatedText = derived(targetTokens, ($tokens) =>
	$tokens
		.filter((t) => t !== '<pad>' && t !== '</s>' && t.trim() !== '')
		.join('')
		.trim()
);

// ─────────────────────────────────────────────────────────────────────────────
// Visualisation controls – Encoder panel
// ─────────────────────────────────────────────────────────────────────────────

/** Which encoder transformer block (0-indexed) to display in detail */
export const encoderSelectedLayer = writable<number>(0);

/** Which attention head within the selected encoder layer to highlight */
export const encoderSelectedHead = writable<number>(0);

// ─────────────────────────────────────────────────────────────────────────────
// Visualisation controls – Decoder self-attention
// ─────────────────────────────────────────────────────────────────────────────

/** Which decoder layer's masked self-attention to show */
export const decoderSelfAttnLayer = writable<number>(0);

/** Which head within the selected decoder self-attention layer */
export const decoderSelfAttnHead = writable<number>(0);

// ─────────────────────────────────────────────────────────────────────────────
// Visualisation controls – Cross-attention
// ─────────────────────────────────────────────────────────────────────────────

/** Which decoder layer's cross-attention to show */
export const crossAttnLayer = writable<number>(0);

/** Which head within the selected cross-attention layer */
export const crossAttnHead = writable<number>(0);

/**
 * The hovered cell in the cross-attention heatmap.
 *   row = target (decoder) token index
 *   col = source (encoder) token index
 */
export const hoveredCrossAttnCell = writable<{ row: number | null; col: number | null }>({
	row: null,
	col: null
});

/** Source token index that should be highlighted (driven by cross-attn hover) */
export const highlightedSourceToken = writable<number | null>(null);

/** Target token index that should be highlighted */
export const highlightedTargetToken = writable<number | null>(null);

// ─────────────────────────────────────────────────────────────────────────────
// Layout / interaction state
// ─────────────────────────────────────────────────────────────────────────────

/** Whether the Encoder block is expanded to show internal detail */
export const isEncoderExpanded = writable<boolean>(false);

/** Whether the Cross-Attention panel is expanded */
export const isCrossAttnExpanded = writable<boolean>(false);

/**
 * When true, generation pauses after each token and waits for the user to
 * click "Next Step".  When false, all tokens are generated as fast as possible.
 */
export const isStepThroughMode = writable<boolean>(false);

// ─────────────────────────────────────────────────────────────────────────────
// Model metadata (re-exported for convenience in components)
// ─────────────────────────────────────────────────────────────────────────────

export const marianEncoderMeta = MARIAN_ENCODER_META;
export const marianDecoderMeta = MARIAN_DECODER_META;
export const marianConfigConst = MARIAN_CONFIG;

// ─────────────────────────────────────────────────────────────────────────────
// Example source sentences (for the demo selector)
// ─────────────────────────────────────────────────────────────────────────────

export const translationExamples: string[] = [
	'The cat sits on the mat.',
	'Artificial intelligence is transforming the world.',
	'She reads a book every morning before breakfast.',
	'The quick brown fox jumps over the lazy dog.',
	'The weather is beautiful today in Paris.'
];

export const initialTranslationExampleIdx = 0;
export const selectedTranslationExampleIdx = writable<number>(initialTranslationExampleIdx);
