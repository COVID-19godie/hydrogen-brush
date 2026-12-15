import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import path from 'path'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: {
    outDir: path.resolve(__dirname, '../dist'),
    emptyOutDir: true,
  },
  server: {
    proxy: {
      '/rd': 'http://127.0.0.1:8765',
      '/agents': 'http://127.0.0.1:8765',
      '/draft': 'http://127.0.0.1:8765',
      '/files': 'http://127.0.0.1:8765',
      '/file': 'http://127.0.0.1:8765',
      '/library': 'http://127.0.0.1:8765',
      '/pair': 'http://127.0.0.1:8765',
    },
  },
})
