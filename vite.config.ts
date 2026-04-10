import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig } from 'vite';
import path from 'path';

export default defineConfig({
	plugins: [sveltekit()],
	css: {
		preprocessorOptions: {
			scss: {
				// Use an absolute path so Vite 6 resolves it correctly in all contexts
				additionalData: `@import '${path.resolve('src/styles/variables.scss').replace(/\\/g, '/')}';`
			}
		}
	},
	server: {
		fs: {
			// Allow serving files from one level up to the project root
			allow: ['..']
		}
	}
});
