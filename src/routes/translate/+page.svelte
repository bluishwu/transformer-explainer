<!--
  /translate  –  Phase 1 Demo Page
  ─────────────────────────────────
  Verifies the full MarianMT inference pipeline in the browser:

    1. Model loading  (downloads ONNX files via @xenova/transformers, shows progress)
    2. Tokenisation   (English source → subword token IDs)
    3. Encoder pass   (hidden states per source token)
    4. Autoregressive decoding  (token by token, with probability bars)
    5. Step-through mode  (pause after each token)

  This page is intentionally self-contained and styled with Tailwind only –
  no dependency on the existing GPT-2 Svelte stores or Sankey diagram.
  It serves as the integration test for Phase 1 and the data foundation
  for Phases 2–4.
-->

<script lang="ts">
	import { onMount } from 'svelte';
	import { get } from 'svelte/store';
	import * as ort from 'onnxruntime-web';

	import { loadMarianModel, runTranslation, computeProbabilities } from '~/utils/translationData';
	import {
		isMarianModelLoading,
		isMarianModelLoaded,
		marianLoadError,
		marianLoadProgress,
		marianTokenizer,
		sourceText,
		sourceTokens,
		sourceTokenIds,
		encoderData,
		decoderSteps,
		currentDecoderStep,
		currentStepData,
		isTranslationRunning,
		translationComplete,
		targetTokens,
		translatedText,
		isStepThroughMode,
		translationExamples,
		selectedTranslationExampleIdx,
		hoveredCrossAttnCell,
		highlightedSourceToken
	} from '~/store/translationStore';
	import { MARIAN_CONFIG } from '~/utils/marianConfig';

	// ── ONNX wasm path (reuse same CDN as the existing GPT-2 page) ──────────
	ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.0/dist/';
	ort.env.logLevel = 'error';

	// ── Local state ──────────────────────────────────────────────────────────
	let userInput = $sourceText;
	let temperature = MARIAN_CONFIG.temperature;
	let stepWaitResolve: (() => void) | null = null;

	// ── Step-through support ─────────────────────────────────────────────────
	// When isStepThroughMode is on, we pass an onStepComplete callback that
	// suspends generation until the user clicks "Next Step".
	function buildStepCallback(): ((step: DecoderStepData) => void) | undefined {
		if (!$isStepThroughMode) return undefined;
		return (_step: DecoderStepData) => {
			return new Promise<void>((resolve) => {
				stepWaitResolve = resolve;
			});
		};
	}

	function advanceStep() {
		if (stepWaitResolve) {
			const fn = stepWaitResolve;
			stepWaitResolve = null;
			fn();
		}
	}

	// ── Model initialisation ─────────────────────────────────────────────────
	onMount(async () => {
		if (!$isMarianModelLoaded && !$isMarianModelLoading) {
			await loadMarianModel();
		}
	});

	// ── Translate ────────────────────────────────────────────────────────────
	async function handleTranslate() {
		if ($isTranslationRunning || !$isMarianModelLoaded) return;
		sourceText.set(userInput);
		await runTranslation({
			tokenizer: get(marianTokenizer),
			sourceText: userInput,
			temperature,
			onStepComplete: buildStepCallback() as any
		});
	}

	// ── Example selector ────────────────────────────────────────────────────
	function selectExample(idx: number) {
		selectedTranslationExampleIdx.set(idx);
		userInput = translationExamples[idx];
		sourceText.set(userInput);
	}

	// ── Colour helpers for hidden-state heatmap ───────────────────────────────
	/**
	 * Map a value in [-scale, +scale] to an rgb string.
	 * Negative → blue, zero → white, positive → red  (diverging scheme).
	 */
	function hiddenStateColor(value: number, scale = 3): string {
		const t = Math.max(-1, Math.min(1, value / scale));
		if (t < 0) {
			const r = Math.round(255 * (1 + t));
			return `rgb(${r},${r},255)`;
		} else {
			const b = Math.round(255 * (1 - t));
			return `rgb(255,${b},${b})`;
		}
	}

	/** Bar width for a probability value (0–100 %) */
	function probBarWidth(prob: number): string {
		return `${(prob * 100).toFixed(1)}%`;
	}

	// ── Reactive: scroll to latest step ─────────────────────────────────────
	let stepsContainer: HTMLDivElement;
	$: if ($decoderSteps.length && stepsContainer) {
		setTimeout(() => {
			stepsContainer?.lastElementChild?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
		}, 50);
	}
</script>

<svelte:head>
	<title>Encoder-Decoder Transformer – Phase 1 Demo</title>
</svelte:head>

<!-- ═══════════════════════════════════════════════════════════════════════ -->
<!--  Page shell                                                             -->
<!-- ═══════════════════════════════════════════════════════════════════════ -->
<div class="min-h-screen bg-gray-50 p-6 font-sans text-gray-800">

	<!-- ── Header ─────────────────────────────────────────────────────────── -->
	<header class="mb-8">
		<h1 class="text-3xl font-bold text-gray-900">
			Encoder-Decoder Transformer
			<span class="ml-2 rounded bg-blue-100 px-2 py-0.5 text-base font-medium text-blue-700">
				Phase 1 · Model Integration
			</span>
		</h1>
		<p class="mt-1 text-sm text-gray-500">
			Helsinki-NLP/opus-mt-en-fr (MarianMT) · 6+6 layers · 8 heads · d_model=512
		</p>
		<a href="/" class="mt-1 inline-block text-sm text-blue-500 underline hover:text-blue-700">
			← Back to GPT-2 Visualiser
		</a>
	</header>

	<!-- ── Model loading banner ───────────────────────────────────────────── -->
	{#if $isMarianModelLoading}
		<div class="mb-6 rounded-lg border border-blue-200 bg-blue-50 p-4">
			<div class="flex items-center gap-3">
				<svg class="h-5 w-5 animate-spin text-blue-500" viewBox="0 0 24 24" fill="none">
					<circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4" />
					<path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z" />
				</svg>
				<div class="flex-1">
					<p class="font-medium text-blue-800">
						Downloading MarianMT ONNX model… {$marianLoadProgress}%
					</p>
					<p class="text-xs text-blue-600">
						First load: ~75 MB (quantised). Cached in browser for subsequent visits.
					</p>
					<div class="mt-2 h-2 w-full rounded bg-blue-200">
						<div
							class="h-2 rounded bg-blue-500 transition-all duration-300"
							style="width:{$marianLoadProgress}%"
						></div>
					</div>
				</div>
			</div>
		</div>
	{/if}

	{#if $marianLoadError}
		<div class="mb-6 rounded-lg border border-red-200 bg-red-50 p-4 text-red-700">
			<strong>Model load error:</strong>
			{$marianLoadError}
		</div>
	{/if}

	{#if $isMarianModelLoaded && !$isMarianModelLoading}
		<div class="mb-4 rounded-lg border border-green-200 bg-green-50 px-4 py-2 text-sm text-green-700">
			✓ Model loaded. Encoder + Decoder ONNX sessions ready.
		</div>
	{/if}

	<!-- ═══════════════════════════════════════════════════════════════════ -->
	<!--  Input panel                                                        -->
	<!-- ═══════════════════════════════════════════════════════════════════ -->
	<section class="mb-6 rounded-xl border border-gray-200 bg-white p-5 shadow-sm">
		<h2 class="mb-3 text-lg font-semibold">Source Text (English)</h2>

		<!-- Example buttons -->
		<div class="mb-3 flex flex-wrap gap-2">
			{#each translationExamples as example, i}
				<button
					class="rounded-full border px-3 py-1 text-xs transition-colors
					       {$selectedTranslationExampleIdx === i
						? 'border-blue-400 bg-blue-50 text-blue-700'
						: 'border-gray-200 bg-gray-50 text-gray-600 hover:border-gray-400'}"
					on:click={() => selectExample(i)}
				>
					Example {i + 1}
				</button>
			{/each}
		</div>

		<textarea
			class="w-full rounded-lg border border-gray-300 p-3 text-sm focus:border-blue-400 focus:outline-none"
			rows="2"
			bind:value={userInput}
			placeholder="Enter English text to translate to French…"
			disabled={$isTranslationRunning}
		></textarea>

		<!-- Controls row -->
		<div class="mt-3 flex flex-wrap items-center gap-4">
			<!-- Temperature slider -->
			<label class="flex items-center gap-2 text-sm text-gray-600">
				<span>Temperature</span>
				<input
					type="range"
					min="0.1"
					max="2.0"
					step="0.05"
					bind:value={temperature}
					class="w-32"
				/>
				<span class="w-8 text-right font-mono">{temperature.toFixed(2)}</span>
			</label>

			<!-- Step-through toggle -->
			<label class="flex cursor-pointer items-center gap-2 text-sm text-gray-600">
				<input type="checkbox" bind:checked={$isStepThroughMode} class="rounded" />
				Step-through mode
			</label>

			<!-- Translate button -->
			<button
				class="ml-auto rounded-lg bg-blue-600 px-5 py-2 text-sm font-medium text-white
				       transition-colors hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
				on:click={handleTranslate}
				disabled={$isTranslationRunning || !$isMarianModelLoaded}
			>
				{#if $isTranslationRunning}
					Translating…
				{:else}
					Translate →
				{/if}
			</button>

			<!-- Step-through: next step button -->
			{#if $isStepThroughMode && $isTranslationRunning && stepWaitResolve}
				<button
					class="rounded-lg border border-blue-300 bg-blue-50 px-4 py-2 text-sm font-medium
					       text-blue-700 transition-colors hover:bg-blue-100"
					on:click={advanceStep}
				>
					Next Token →
				</button>
			{/if}
		</div>
	</section>

	<!-- ═══════════════════════════════════════════════════════════════════ -->
	<!--  Main visualisation: Encoder | Decoder  (side by side)             -->
	<!-- ═══════════════════════════════════════════════════════════════════ -->
	<div class="grid grid-cols-1 gap-6 lg:grid-cols-2">

		<!-- ── LEFT: Encoder ──────────────────────────────────────────────── -->
		<section class="rounded-xl border border-gray-200 bg-white p-5 shadow-sm">
			<h2 class="mb-1 text-lg font-semibold text-teal-700">Encoder</h2>
			<p class="mb-4 text-xs text-gray-400">
				6 layers · bidirectional self-attention · source (English) tokens
			</p>

			<!-- Source tokens -->
			{#if $sourceTokens.length > 0}
				<div class="mb-4">
					<p class="mb-1 text-xs font-medium uppercase tracking-wide text-gray-400">
						Source tokens ({$sourceTokens.length})
					</p>
					<div class="flex flex-wrap gap-1">
						{#each $sourceTokens as token, i}
							<span
								role="button"
								tabindex="0"
								class="cursor-default rounded border px-2 py-0.5 text-xs font-mono
								       transition-colors
								       {$highlightedSourceToken === i
									? 'border-teal-400 bg-teal-100 text-teal-800'
									: 'border-gray-200 bg-gray-50 text-gray-700'}"
								on:mouseenter={() => highlightedSourceToken.set(i)}
								on:mouseleave={() => highlightedSourceToken.set(null)}
								on:keydown={() => {}}
							>
								{token}
								<span class="ml-1 text-gray-400">{$sourceTokenIds[i]}</span>
							</span>
						{/each}
					</div>
				</div>

				<!-- Encoder hidden states heatmap -->
				{#if $encoderData}
					<div>
						<p class="mb-1 text-xs font-medium uppercase tracking-wide text-gray-400">
							Encoder hidden states — last layer
							<span class="ml-1 text-gray-300">({$encoderData.dims[1]} × {$encoderData.dims[2]})</span>
						</p>
						<p class="mb-2 text-xs text-gray-400">
							Each row = one source token · each cell = one of 512 dimensions
							(blue = negative, red = positive)
						</p>
						<div class="overflow-x-auto rounded border border-gray-100">
							<div class="inline-block">
								{#each $encoderData.hiddenStates as row, tokenIdx}
									<div
										class="flex items-center gap-0.5 px-1 py-0.5 transition-colors
										       {$highlightedSourceToken === tokenIdx ? 'bg-teal-50' : ''}"
									>
										<!-- Token label -->
										<span
											class="mr-1 w-20 shrink-0 truncate text-right text-xs font-mono text-gray-500"
										>
											{$sourceTokens[tokenIdx]}
										</span>
										<!-- Dimension cells (show first 64 dims for readability) -->
										{#each row.slice(0, 64) as val}
											<div
												class="h-3 w-3 shrink-0 rounded-sm"
												style="background-color:{hiddenStateColor(val)}"
												title={val.toFixed(3)}
											></div>
										{/each}
										<span class="ml-1 text-xs text-gray-300">…</span>
									</div>
								{/each}
							</div>
						</div>
						<p class="mt-1 text-xs text-gray-300">
							Showing first 64 of {$encoderData.dims[2]} dimensions
						</p>
					</div>

					<!-- Phase 3 placeholder notice -->
					<div class="mt-4 rounded border border-dashed border-gray-200 bg-gray-50 p-3 text-xs text-gray-400">
						<strong class="text-gray-500">Phase 3 (planned):</strong> Self-attention matrices
						[6 layers × 8 heads × {$sourceTokens.length} × {$sourceTokens.length}] will appear
						here once a custom ONNX export with <code>output_attentions=True</code> is available.
					</div>
				{:else if !$isMarianModelLoaded}
					<p class="text-sm text-gray-400 italic">Waiting for model to load…</p>
				{:else}
					<p class="text-sm text-gray-400 italic">Click Translate to run encoder.</p>
				{/if}
			{:else}
				<p class="text-sm text-gray-400 italic">Enter source text and click Translate.</p>
			{/if}
		</section>

		<!-- ── RIGHT: Decoder ─────────────────────────────────────────────── -->
		<section class="rounded-xl border border-gray-200 bg-white p-5 shadow-sm">
			<h2 class="mb-1 text-lg font-semibold text-purple-700">Decoder</h2>
			<p class="mb-4 text-xs text-gray-400">
				6 layers · masked self-attention + cross-attention · target (French) tokens
			</p>

			<!-- Final translation output -->
			{#if $translatedText}
				<div class="mb-4 rounded-lg bg-purple-50 px-4 py-3">
					<p class="text-xs font-medium uppercase tracking-wide text-purple-400">Translation</p>
					<p class="mt-1 text-xl font-medium text-purple-900">{$translatedText}</p>
				</div>
			{/if}

			<!-- Step-by-step token generation -->
			{#if $decoderSteps.length > 0}
				<div class="mb-3 flex items-center justify-between">
					<p class="text-xs font-medium uppercase tracking-wide text-gray-400">
						Generation steps ({$decoderSteps.length} tokens)
					</p>
					{#if $translationComplete}
						<span class="rounded bg-green-100 px-2 py-0.5 text-xs text-green-700">Complete</span>
					{:else}
						<span class="rounded bg-yellow-100 px-2 py-0.5 text-xs text-yellow-700">
							Generating…
						</span>
					{/if}
				</div>

				<!-- Step navigator (click to inspect a step) -->
				<div class="mb-3 flex flex-wrap gap-1">
					{#each $decoderSteps as step}
						<button
							class="rounded border px-2 py-0.5 text-xs font-mono transition-colors
							       {$currentDecoderStep === step.stepIndex
								? 'border-purple-400 bg-purple-100 text-purple-800'
								: 'border-gray-200 bg-gray-50 text-gray-600 hover:border-gray-400'}"
							on:click={() => currentDecoderStep.set(step.stepIndex)}
						>
							{step.generatedToken}
						</button>
					{/each}
				</div>

				<!-- Current step detail panel -->
				{#if $currentStepData}
					{@const step = $currentStepData}
					<div class="rounded-lg border border-purple-100 bg-purple-50 p-3">
						<p class="mb-2 text-xs font-medium text-purple-700">
							Step {step.stepIndex + 1} — generating:
							<code class="ml-1 rounded bg-purple-200 px-1 py-0.5 font-bold text-purple-900">
								{step.generatedToken}
							</code>
							<span class="ml-2 text-purple-400">
								({(step.probability * 100).toFixed(1)}% probability)
							</span>
						</p>

						<!-- Decoder context tokens -->
						<div class="mb-3">
							<p class="mb-1 text-xs text-purple-400">Decoder input (context so far):</p>
							<div class="flex flex-wrap gap-1">
								{#each step.decoderTokens as tok}
									<span class="rounded border border-purple-200 bg-white px-1.5 py-0.5 text-xs font-mono text-purple-700">
										{tok}
									</span>
								{/each}
							</div>
						</div>

						<!-- Top-K probability bars -->
						<div>
							<p class="mb-1 text-xs text-purple-400">Top-10 token probabilities:</p>
							<div class="space-y-0.5">
								{#each step.topProbabilities.slice(0, 10) as prob}
									<div class="flex items-center gap-2 text-xs">
										<span class="w-24 shrink-0 truncate text-right font-mono text-gray-600">
											{prob.token}
										</span>
										<div class="relative h-4 flex-1 rounded bg-gray-100">
											<div
												class="absolute inset-y-0 left-0 rounded transition-all
												       {prob.rank === 0
													? 'bg-purple-500'
													: 'bg-purple-200'}"
												style="width:{probBarWidth(prob.probability)}"
											></div>
										</div>
										<span class="w-12 shrink-0 text-right text-gray-500">
											{(prob.probability * 100).toFixed(1)}%
										</span>
									</div>
								{/each}
							</div>
						</div>

						<!-- Cross-attention placeholder -->
						<div class="mt-3 rounded border border-dashed border-purple-200 p-2 text-xs text-purple-300">
							<strong class="text-purple-400">Phase 3 (planned):</strong>
							Cross-attention heatmap [dec_tokens × src_tokens] will show which source
							tokens this decoder step is attending to.
						</div>
					</div>
				{/if}

				<!-- All steps scrollable list -->
				<div
					class="mt-4 max-h-48 space-y-1 overflow-y-auto rounded border border-gray-100 p-2"
					bind:this={stepsContainer}
				>
					{#each $decoderSteps as step}
						<div
							role="button"
							tabindex="0"
							class="flex cursor-pointer items-center gap-2 rounded px-2 py-1 text-xs transition-colors
							       {$currentDecoderStep === step.stepIndex
								? 'bg-purple-50 text-purple-700'
								: 'text-gray-500 hover:bg-gray-50'}"
							on:click={() => currentDecoderStep.set(step.stepIndex)}
							on:keydown={(e) => e.key === 'Enter' && currentDecoderStep.set(step.stepIndex)}
						>
							<span class="w-5 shrink-0 text-right text-gray-300">{step.stepIndex + 1}.</span>
							<code class="w-24 shrink-0 font-medium">{step.generatedToken}</code>
							<div class="relative h-2 flex-1 rounded bg-gray-100">
								<div
									class="absolute inset-y-0 left-0 rounded bg-purple-300"
									style="width:{probBarWidth(step.probability)}"
								></div>
							</div>
							<span class="w-12 shrink-0 text-right text-gray-400">
								{(step.probability * 100).toFixed(0)}%
							</span>
						</div>
					{/each}
				</div>
			{:else if $isTranslationRunning}
				<p class="text-sm italic text-gray-400">Running encoder…</p>
			{:else}
				<p class="text-sm italic text-gray-400">Click Translate to start generation.</p>
			{/if}
		</section>
	</div>

	<!-- ═══════════════════════════════════════════════════════════════════ -->
	<!--  Debug / diagnostics panel (collapsed by default)                   -->
	<!-- ═══════════════════════════════════════════════════════════════════ -->
	<details class="mt-6 rounded-xl border border-gray-200 bg-white shadow-sm">
		<summary class="cursor-pointer px-5 py-3 text-sm font-medium text-gray-600 hover:text-gray-900">
			🔍 Diagnostics &amp; Phase roadmap
		</summary>
		<div class="border-t border-gray-100 p-5 text-sm text-gray-600">

			<h3 class="mb-2 font-semibold">Current status (Phase 1)</h3>
			<ul class="mb-4 space-y-1 pl-4 text-xs">
				<li class="text-green-600">✓ MarianMT ONNX loaded via @xenova/transformers</li>
				<li class="text-green-600">✓ Encoder forward pass → last_hidden_state</li>
				<li class="text-green-600">✓ Decoder autoregressive loop with KV caching</li>
				<li class="text-green-600">✓ Top-K probability distribution per step</li>
				<li class="text-green-600">✓ Step-through mode for teaching</li>
				<li class="text-yellow-600">⟳ Attention weights (selfAttentions, crossAttentions) = null</li>
			</ul>

			<h3 class="mb-2 font-semibold">Roadmap</h3>
			<ul class="mb-4 space-y-1 pl-4 text-xs">
				<li><strong>Phase 2</strong>: Encoder visualisation — embedding, positional encoding,
					self-attention matrix (bidirectional, no mask)</li>
				<li><strong>Phase 3</strong>: Cross-attention — custom ONNX export with
					<code>output_attentions=True</code>; heatmap [dec_tokens × src_tokens]</li>
				<li><strong>Phase 4</strong>: Full Encoder-Decoder layout with animated data flow,
					teaching article</li>
			</ul>

			<h3 class="mb-2 font-semibold">Store snapshot</h3>
			<pre class="overflow-x-auto rounded bg-gray-50 p-3 text-xs leading-relaxed text-gray-500">
modelLoaded : {$isMarianModelLoaded}
sourceTokens: [{$sourceTokens.join(', ')}]
encDims     : {JSON.stringify($encoderData?.dims)}
decoderSteps: {$decoderSteps.length} steps generated
translated  : {$translatedText || '(none yet)'}
			</pre>
		</div>
	</details>

</div>

<style>
	/* ensure the page scrolls independently of the main app layout */
	:global(html, body) {
		height: auto;
	}
</style>
