import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { viteSingleFile } from 'vite-plugin-singlefile';

// `base: './'` keeps every URL relative, so the build works from any static
// host or sub-path (e.g. https://<user>.github.io/<repo>/) or straight from disk.
export default defineConfig({
  base: './',
  plugins: [react(), viteSingleFile()],
  worker: { format: 'es' },
});
