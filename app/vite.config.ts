import { svelte } from '@sveltejs/vite-plugin-svelte';
import { defineConfig } from 'vitest/config';
import { splitData } from './tools/split.ts';

// Relative base so the same build works from any folder (local preview or a GitHub Pages subpath).
export default defineConfig({
  base: './',
  plugins: [svelte(), splitData()],
  build: { target: 'es2022', chunkSizeWarningLimit: 600 },
  test: { include: ['tests/**/*.test.ts'], environment: 'node', testTimeout: 60000 },
});
