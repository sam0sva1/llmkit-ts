import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vitest/config';

export default defineConfig({
  resolve: {
    alias: [
      // Mirrors the "paths" mapping in tsconfig.json: example.test.ts uses
      // the real consumer-facing specifiers, resolved to src without a build.
      {
        find: /^@sam0sva1\/llmkit\/(.*)$/,
        replacement: fileURLToPath(new URL('./src/$1/index.ts', import.meta.url)),
      },
    ],
  },
  test: {
    include: ['src/**/*.test.ts', 'example.test.ts'],
  },
});
